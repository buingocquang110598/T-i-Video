"""Tạo video có phụ đề tiếng Việt (Vietsub) tự động.

Quy trình một job (chạy nền, app hỏi tiến độ qua GET /api/subtitle/{id}):
 1. Lấy link video (Douyin / Bilibili) và tải về máy chủ
 2. Tách âm thanh 16 kHz mono (nhỏ gọn để gửi đi nhận dạng)
 3. Nhận dạng giọng nói bằng Whisper trên Groq  -> các câu kèm thời gian
 4. Dịch sang tiếng Việt (LLM trên Groq, dự phòng Google Translate)
 5. Tạo file phụ đề ASS/SRT và dùng ffmpeg in phụ đề lên video

Cần biến môi trường GROQ_API_KEY (miễn phí tại https://console.groq.com/keys).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass, field

import httpx

from .errors import ExtractError
from .extractors import bili_headers, extract_bilibili, extract_douyin, get_streams
from .utils import MOBILE_UA, detect_platform, extract_url

log = logging.getLogger("subtitle")

GROQ_BASE = "https://api.groq.com/openai/v1"
STT_MODEL = os.getenv("GROQ_STT_MODEL", "whisper-large-v3")
LLM_MODEL = os.getenv("GROQ_TRANSLATE_MODEL", "").strip()   # để trống = tự chọn model đang có trên Groq
# Thứ tự ưu tiên khi tự chọn (model nào Groq còn cung cấp thì dùng model đó)
LLM_PREFERENCE = (
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "moonshotai/kimi-k2-instruct",
    "qwen/qwen3-32b",
    "openai/gpt-oss-20b",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "llama-3.1-8b-instant",
)
MAX_DURATION = int(os.getenv("SUB_MAX_DURATION", "900"))       # giây
X264_PRESET = os.getenv("SUB_X264_PRESET", "veryfast")           # máy yếu: ultrafast
MAX_SHORT_SIDE = int(os.getenv("SUB_MAX_SHORT_SIDE", "720"))     # thu nhỏ về 720p cho nhanh
FONT_NAME = os.getenv("SUB_FONT", "DejaVu Sans")
FONT_DIR = os.getenv("SUB_FONT_DIR", "/usr/share/fonts")
JOB_TTL = int(os.getenv("SUB_JOB_TTL", "3600"))                  # giữ kết quả 1 giờ
JOB_SEMAPHORE = asyncio.Semaphore(int(os.getenv("MAX_PARALLEL_SUB_JOBS", "1")))
GROQ_AUDIO_LIMIT = 24 * 1024 * 1024


def groq_key() -> str:
    return os.getenv("GROQ_API_KEY", "").strip()


@dataclass
class Job:
    id: str
    mode: str
    status: str = "queued"            # queued | running | done | error | cancelled
    step: str = "Đang xếp hàng..."
    progress: float = -1.0            # 0..1, -1 = không xác định
    error: str | None = None
    title: str = "video"
    platform: str | None = None
    tmpdir: str = ""
    out_path: str | None = None
    srt_path: str | None = None
    segments: int = 0
    source_lang: str | None = None
    created: float = field(default_factory=time.time)
    finished: float | None = None
    task: asyncio.Task | None = None

    def public(self) -> dict:
        return {
            "id": self.id,
            "status": self.status,
            "step": self.step,
            "progress": round(self.progress, 4),
            "error": self.error,
            "title": self.title,
            "platform": self.platform,
            "mode": self.mode,
            "segments": self.segments,
            "source_lang": self.source_lang,
            "video_path": f"/api/subtitle/{self.id}/video" if self.status == "done" else None,
            "srt_path": f"/api/subtitle/{self.id}/srt" if self.status == "done" else None,
        }


JOBS: dict[str, Job] = {}


# ============================================================================ quản lý job
def start_job(text: str, mode: str, ffmpeg: str | None) -> Job:
    if not groq_key():
        raise ExtractError(
            503,
            "SUBTITLE_NOT_CONFIGURED",
            "Máy chủ chưa cấu hình GROQ_API_KEY nên chưa dịch được. Xem hướng dẫn trong README.",
        )
    if not ffmpeg:
        raise ExtractError(501, "FFMPEG_MISSING", "Máy chủ chưa cài ffmpeg.")
    running = [j for j in JOBS.values() if j.status in ("queued", "running")]
    if len(running) >= 5:
        raise ExtractError(429, "BUSY", "Máy chủ đang bận xử lý nhiều video, thử lại sau ít phút.")

    job = Job(id=uuid.uuid4().hex[:16], mode=mode)
    job.tmpdir = tempfile.mkdtemp(prefix="sub_")
    JOBS[job.id] = job
    job.task = asyncio.create_task(_run(job, text, ffmpeg))
    return job


def get_job(job_id: str) -> Job:
    job = JOBS.get(job_id)
    if not job:
        raise ExtractError(404, "JOB_NOT_FOUND", "Không tìm thấy tiến trình (có thể đã hết hạn hoặc máy chủ vừa khởi động lại).")
    return job


def cancel_job(job_id: str) -> None:
    job = get_job(job_id)
    if job.task and not job.task.done():
        job.task.cancel()
    job.status = "cancelled"
    job.step = "Đã hủy"


def cleanup_jobs() -> None:
    now = time.time()
    for jid in list(JOBS):
        job = JOBS[jid]
        ended = job.finished or job.created
        if job.status in ("done", "error", "cancelled") and now - ended > JOB_TTL:
            shutil.rmtree(job.tmpdir, ignore_errors=True)
            JOBS.pop(jid, None)


async def cleanup_loop() -> None:
    while True:
        await asyncio.sleep(300)
        try:
            cleanup_jobs()
        except Exception:  # pragma: no cover
            log.exception("cleanup lỗi")


# ============================================================================ chạy job
async def _run(job: Job, text: str, ffmpeg: str) -> None:
    client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=15.0), headers={"User-Agent": MOBILE_UA})
    try:
        async with JOB_SEMAPHORE:
            job.status = "running"
            await _pipeline(job, text, ffmpeg, client)
        job.status = "done"
        job.step = "Hoàn tất"
        job.progress = 1.0
    except asyncio.CancelledError:
        job.status = "cancelled"
        job.step = "Đã hủy"
    except ExtractError as exc:
        job.status = "error"
        job.error = exc.message
        log.warning("Job %s lỗi: %s", job.id, exc.message)
    except Exception as exc:
        job.status = "error"
        job.error = "Lỗi không mong muốn khi tạo phụ đề. Thử lại sau."
        log.exception("Job %s lỗi: %s", job.id, exc)
    finally:
        job.finished = time.time()
        await client.aclose()
        if job.status != "done":
            shutil.rmtree(job.tmpdir, ignore_errors=True)


async def _pipeline(job: Job, text: str, ffmpeg: str, client: httpx.AsyncClient) -> None:
    tmp = job.tmpdir
    video_path = os.path.join(tmp, "input.mp4")

    # ---- 1. thông tin + tải video
    job.step, job.progress = "Đang lấy thông tin video...", -1
    url = extract_url(text)
    platform = detect_platform(url)
    job.platform = platform

    if platform == "douyin":
        data = await extract_douyin(client, url)
        if not data.video_url:
            raise ExtractError(422, "NO_VIDEO", "Bài đăng dạng ảnh không có lời thoại để dịch.")
        job.title = data.title
        _check_duration(data.duration)
        await _download(client, [data.video_url], {"User-Agent": MOBILE_UA, "Referer": "https://www.douyin.com/"}, video_path, job, "Đang tải video về máy chủ...")
    else:
        data, extra = await extract_bilibili(client, url)
        job.title = data.title
        _check_duration(data.duration)
        streams = await get_streams(client, extra.bvid, extra.cid)
        hdr = bili_headers()
        if streams.progressive:
            await _download(client, streams.progressive, hdr, video_path, job, "Đang tải video về máy chủ...")
        elif streams.dash_video and streams.dash_audio:
            v, a = os.path.join(tmp, "v.m4s"), os.path.join(tmp, "a.m4s")
            await _download(client, streams.dash_video, hdr, v, job, "Đang tải hình về máy chủ...")
            await _download(client, streams.dash_audio, hdr, a, job, "Đang tải tiếng về máy chủ...")
            await _ffmpeg(ffmpeg, ["-i", v, "-i", a, "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", video_path], tmp)
        else:
            raise ExtractError(404, "NO_MEDIA", "Không lấy được luồng video Bilibili.")

    info = await _probe(ffmpeg, video_path)
    _check_duration(info["duration"])
    if not info["has_audio"]:
        raise ExtractError(422, "NO_AUDIO", "Video không có âm thanh nên không có lời thoại để dịch.")

    # ---- 2. tách âm thanh
    job.step, job.progress = "Đang tách âm thanh...", -1
    audio_path = os.path.join(tmp, "audio.mp3")
    await _ffmpeg(ffmpeg, ["-i", video_path, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", audio_path], tmp)
    if os.path.getsize(audio_path) > GROQ_AUDIO_LIMIT:
        await _ffmpeg(ffmpeg, ["-i", video_path, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "16k", "-y", audio_path], tmp)
    if os.path.getsize(audio_path) > GROQ_AUDIO_LIMIT:
        raise ExtractError(413, "TOO_LONG", "Video quá dài để nhận dạng giọng nói (giới hạn ~25 MB âm thanh).")

    # ---- 3. nhận dạng giọng nói
    job.step = "Đang nhận dạng giọng nói (Whisper)..."
    segments, lang = await _transcribe(client, audio_path)
    if not segments:
        raise ExtractError(422, "NO_SPEECH", "Không nghe thấy lời thoại nào trong video (có thể chỉ có nhạc).")
    job.segments = len(segments)
    job.source_lang = lang

    # ---- 4. dịch
    if (lang or "").lower() in ("vietnamese", "vi"):
        vi_texts = [s["text"] for s in segments]
    else:
        job.step = f"Đang dịch {len(segments)} câu sang tiếng Việt..."
        vi_texts = await _translate_all(client, [s["text"] for s in segments], job)

    cues = [
        {"start": s["start"], "end": s["end"], "text": t.strip()}
        for s, t in zip(segments, vi_texts)
        if t and t.strip()
    ]
    if not cues:
        raise ExtractError(502, "TRANSLATE_FAILED", "Dịch phụ đề thất bại, thử lại sau.")

    # ---- 5. phụ đề + ghép
    srt_path = os.path.join(tmp, "vietsub.srt")
    with open(srt_path, "w", encoding="utf-8") as fh:
        fh.write(_to_srt(cues))
    job.srt_path = srt_path

    w, h = _even_scale(info["width"], info["height"])
    bar_h = 0
    if job.mode == "bar":
        bar_h = _even(_font_size(w, h) * 4.3)  # đủ chỗ cho 3 dòng chữ
    with open(os.path.join(tmp, "sub.ass"), "w", encoding="utf-8") as fh:
        fh.write(_to_ass(cues, w, h, bar_h))

    vf = [f"scale={w}:{h}:flags=bicubic", "setsar=1"]
    if bar_h:
        vf.append(f"pad={w}:{h + bar_h}:0:0:black")
    vf.append(f"ass=sub.ass:fontsdir={FONT_DIR}")

    job.step, job.progress = "Đang ghép phụ đề vào video...", 0.0
    out_path = os.path.join(tmp, "output.mp4")
    await _ffmpeg(
        ffmpeg,
        [
            "-i", video_path, "-vf", ",".join(vf),
            "-c:v", "libx264", "-preset", X264_PRESET, "-crf", "23", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", out_path,
        ],
        tmp,
        job=job,
        duration=info["duration"],
    )
    job.out_path = out_path
    for p in (video_path, audio_path):
        try:
            os.remove(p)
        except OSError:
            pass


def _check_duration(seconds: float | None) -> None:
    if seconds and seconds > MAX_DURATION:
        raise ExtractError(
            413, "TOO_LONG", f"Video dài {int(seconds // 60)} phút, vượt giới hạn {MAX_DURATION // 60} phút cho tính năng phụ đề."
        )


def _font_size(w: int, h: int) -> int:
    return max(16, round(min(w, h) * 0.05))


def _even(n: float) -> int:
    n = int(round(n))
    return n if n % 2 == 0 else n + 1


def _even_scale(w: int, h: int) -> tuple[int, int]:
    short = min(w, h)
    if short > MAX_SHORT_SIDE:
        ratio = MAX_SHORT_SIDE / short
        w, h = w * ratio, h * ratio
    return _even(w) or 2, _even(h) or 2


# ============================================================================ tải file
async def _download(client: httpx.AsyncClient, candidates: list[str], headers: dict, path: str, job: Job, label: str) -> None:
    job.step, job.progress = label, -1
    last = "không phản hồi"
    for url in candidates:
        try:
            async with client.stream("GET", url, headers=headers, follow_redirects=True, timeout=httpx.Timeout(60.0, connect=10.0)) as resp:
                if resp.status_code >= 400:
                    last = f"HTTP {resp.status_code}"
                    continue
                total = int(resp.headers.get("content-length") or 0)
                done = 0
                with open(path, "wb") as fh:
                    async for chunk in resp.aiter_bytes(256 * 1024):
                        fh.write(chunk)
                        done += len(chunk)
                        job.progress = done / total if total else -1
                return
        except httpx.HTTPError as exc:
            last = str(exc)
    raise ExtractError(502, "DOWNLOAD_FAILED", f"Máy chủ gốc từ chối cho tải video ({last}).")


# ============================================================================ ffmpeg
async def _ffmpeg(ffmpeg: str, args: list[str], cwd: str, job: Job | None = None, duration: float | None = None) -> None:
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostats", "-y"]
    if job is not None:
        cmd += ["-progress", "pipe:1"]
    cmd += args
    proc = await asyncio.create_subprocess_exec(
        *cmd, cwd=cwd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    stderr_chunks: list[bytes] = []

    async def read_err():
        while True:
            chunk = await proc.stderr.read(4096)
            if not chunk:
                break
            stderr_chunks.append(chunk)

    async def read_progress():
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            if job is not None and duration:
                m = re.match(rb"out_time_(?:us|ms)=(\d+)", line)
                if m:
                    job.progress = min(0.999, int(m.group(1)) / 1_000_000 / duration)

    try:
        await asyncio.gather(read_err(), read_progress(), proc.wait())
    except asyncio.CancelledError:
        proc.kill()
        raise
    if proc.returncode != 0:
        err = b"".join(stderr_chunks).decode(errors="ignore")[-600:]
        log.error("ffmpeg lỗi: %s", err)
        raise ExtractError(502, "FFMPEG_FAILED", "Xử lý video bằng ffmpeg thất bại.")


async def _probe(ffmpeg: str, path: str) -> dict:
    ffprobe = shutil.which("ffprobe") or os.path.join(os.path.dirname(ffmpeg), "ffprobe")
    proc = await asyncio.create_subprocess_exec(
        ffprobe, "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    out, _ = await proc.communicate()
    try:
        data = json.loads(out or b"{}")
    except ValueError:
        data = {}
    streams = data.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not v:
        raise ExtractError(422, "BAD_VIDEO", "File tải về không phải video hợp lệ.")
    width, height = int(v.get("width") or 0), int(v.get("height") or 0)
    rotate = 0
    try:
        rotate = int((v.get("tags") or {}).get("rotate") or 0)
    except ValueError:
        pass
    for sd in v.get("side_data_list") or []:
        if "rotation" in sd:
            rotate = int(sd["rotation"])
    if abs(rotate) in (90, 270):
        width, height = height, width
    duration = float((data.get("format") or {}).get("duration") or v.get("duration") or 0)
    return {
        "width": width,
        "height": height,
        "duration": duration,
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
    }


# ============================================================================ nhận dạng giọng nói
async def _transcribe(client: httpx.AsyncClient, audio_path: str) -> tuple[list[dict], str | None]:
    with open(audio_path, "rb") as fh:
        audio = fh.read()
    for attempt in range(3):
        try:
            resp = await client.post(
                f"{GROQ_BASE}/audio/transcriptions",
                headers={"Authorization": f"Bearer {groq_key()}"},
                data={"model": STT_MODEL, "response_format": "verbose_json", "temperature": "0"},
                files={"file": ("audio.mp3", audio, "audio/mpeg")},
                timeout=httpx.Timeout(300.0, connect=15.0),
            )
        except httpx.HTTPError as exc:
            if attempt == 2:
                raise ExtractError(502, "STT_FAILED", f"Không kết nối được dịch vụ nhận dạng giọng nói: {exc}") from exc
            await asyncio.sleep(3)
            continue
        if resp.status_code == 429 and attempt < 2:
            await asyncio.sleep(float(resp.headers.get("retry-after") or 10))
            continue
        if resp.status_code == 401:
            raise ExtractError(503, "BAD_GROQ_KEY", "GROQ_API_KEY không hợp lệ, hãy kiểm tra lại trên Render.")
        if resp.status_code >= 400:
            raise ExtractError(502, "STT_FAILED", f"Nhận dạng giọng nói lỗi (HTTP {resp.status_code}): {resp.text[:200]}")
        data = resp.json()
        segs = []
        for s in data.get("segments") or []:
            text = (s.get("text") or "").strip()
            # bỏ các đoạn Whisper "ảo giác" khi chỉ có nhạc nền
            if not text or (s.get("no_speech_prob") or 0) > 0.8:
                continue
            segs.append({"start": float(s["start"]), "end": float(s["end"]), "text": text})
        return _merge_short(segs), data.get("language")
    raise ExtractError(502, "STT_FAILED", "Nhận dạng giọng nói thất bại.")


def _merge_short(segs: list[dict]) -> list[dict]:
    """Gộp các đoạn quá ngắn liền nhau để phụ đề không nháy liên tục."""
    out: list[dict] = []
    for s in segs:
        if out and (s["end"] - s["start"] < 0.8) and (s["start"] - out[-1]["end"] < 0.3) and len(out[-1]["text"]) < 40:
            out[-1]["end"] = s["end"]
            out[-1]["text"] += " " + s["text"]
        else:
            out.append(dict(s))
    return out


# ============================================================================ dịch
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_model_cache: dict = {"models": None, "at": 0.0}


def _looks_untranslated(text: str) -> bool:
    """Còn từ 2 chữ Hán/Kana trở lên => coi như chưa dịch."""
    return not text or not text.strip() or len(_CJK_RE.findall(text)) >= 2


async def _groq_models(client: httpx.AsyncClient) -> list[str]:
    """Danh sách model chat đang có trên Groq (cache 1 giờ)."""
    if LLM_MODEL:
        return [LLM_MODEL]
    if _model_cache["models"] and time.time() - _model_cache["at"] < 3600:
        return _model_cache["models"]
    available: set[str] = set()
    try:
        resp = await client.get(f"{GROQ_BASE}/models", headers={"Authorization": f"Bearer {groq_key()}"}, timeout=20)
        resp.raise_for_status()
        for m in resp.json().get("data") or []:
            mid = m.get("id") or ""
            if m.get("active", True) and not re.search(r"whisper|guard|tts|playai|orpheus|distil|compound|prompt", mid, re.I):
                available.add(mid)
    except Exception as exc:
        log.warning("Không lấy được danh sách model Groq: %s", exc)
    ordered = [m for m in LLM_PREFERENCE if m in available] or list(LLM_PREFERENCE[:3])
    _model_cache.update(models=ordered[:3], at=time.time())
    log.info("Model dịch sẽ dùng: %s", ordered[:3])
    return ordered[:3]


def _parse_json_reply(content: str) -> dict:
    content = re.sub(r"<think>.*?</think>", "", content or "", flags=re.S).strip()
    content = re.sub(r"^```(?:json)?|```$", "", content, flags=re.M).strip()
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("model không trả JSON")
    return json.loads(content[start:end + 1])


async def _translate_all(client: httpx.AsyncClient, texts: list[str], job: Job) -> list[str]:
    result: list[str] = []
    batch = 30
    for i in range(0, len(texts), batch):
        chunk = texts[i:i + batch]
        job.progress = i / len(texts)
        translated: list[str] | None = None
        try:
            translated = await _translate_llm(client, chunk)
        except Exception as exc:
            log.warning("Dịch bằng Groq lỗi: %s", exc)
        if translated is None:
            try:
                translated = await _translate_google(client, chunk)
            except Exception as exc:
                log.warning("Google Translate lỗi: %s", exc)
                translated = [""] * len(chunk)
        # Câu nào còn chữ Hán -> dịch lại riêng từng câu
        for k, (src, vi) in enumerate(zip(chunk, translated)):
            if _looks_untranslated(vi):
                translated[k] = await _translate_one(client, src)
        result.extend(translated)

    bad = sum(1 for t in result if _looks_untranslated(t))
    if bad > len(result) * 0.3:
        raise ExtractError(
            502,
            "TRANSLATE_FAILED",
            f"Dịch sang tiếng Việt thất bại ({bad}/{len(result)} câu). Kiểm tra GROQ_API_KEY hoặc thử lại sau.",
        )
    job.progress = 1.0
    # Câu lẻ không dịch được thì bỏ trống (không in chữ Trung lên video)
    return ["" if _looks_untranslated(t) else t for t in result]


async def _translate_one(client: httpx.AsyncClient, text: str) -> str:
    try:
        out = await _translate_llm(client, [text])
        if not _looks_untranslated(out[0]):
            return out[0]
    except Exception:
        pass
    try:
        out = await _translate_google(client, [text])
        return out[0]
    except Exception:
        return ""


async def _translate_llm(client: httpx.AsyncClient, lines: list[str]) -> list[str]:
    payload_lines = [{"i": idx, "t": t} for idx, t in enumerate(lines)]
    system = (
        "Bạn là biên dịch viên phụ đề phim chuyên nghiệp. Dịch TỪNG câu thoại sang TIẾNG VIỆT tự nhiên, "
        "ngắn gọn, đúng văn nói, giữ mạch ngữ cảnh giữa các câu. Tên riêng tiếng Trung dùng âm Hán Việt. "
        "Tuyệt đối không giữ lại chữ Hán. Không giải thích. Chỉ trả về JSON dạng "
        "{\"items\":[{\"i\":0,\"vi\":\"...\"}]} có đủ mọi i."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps({"items": payload_lines}, ensure_ascii=False)},
    ]
    last_err: Exception | None = None
    for model in await _groq_models(client):
        for use_json_mode in (True, False):
            body = {"model": model, "temperature": 0.2, "messages": messages}
            if use_json_mode:
                body["response_format"] = {"type": "json_object"}
            try:
                resp = await client.post(
                    f"{GROQ_BASE}/chat/completions",
                    headers={"Authorization": f"Bearer {groq_key()}"},
                    json=body,
                    timeout=httpx.Timeout(120.0, connect=15.0),
                )
                if resp.status_code == 429:
                    await asyncio.sleep(min(20.0, float(resp.headers.get("retry-after") or 8)))
                    resp = await client.post(
                        f"{GROQ_BASE}/chat/completions",
                        headers={"Authorization": f"Bearer {groq_key()}"},
                        json=body,
                        timeout=httpx.Timeout(120.0, connect=15.0),
                    )
                if resp.status_code >= 400:
                    raise RuntimeError(f"{model}: HTTP {resp.status_code} {resp.text[:200]}")
                data = _parse_json_reply(resp.json()["choices"][0]["message"]["content"])
                items = data.get("items") or []
                mapping = {int(it["i"]): str(it.get("vi") or "").strip() for it in items if "i" in it}
                out = [mapping.get(idx, "") for idx in range(len(lines))]
                if sum(1 for t in out if _looks_untranslated(t)) > len(lines) * 0.2:
                    raise RuntimeError(f"{model}: kết quả còn nhiều câu chưa dịch")
                return out
            except Exception as exc:
                last_err = exc
                log.warning("Groq dịch lỗi (%s, json_mode=%s): %s", model, use_json_mode, exc)
    raise RuntimeError(f"Không model Groq nào dịch được: {last_err}")


async def _translate_google(client: httpx.AsyncClient, lines: list[str]) -> list[str]:
    async def one(text: str) -> str:
        resp = await client.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "auto", "tl": "vi", "dt": "t", "q": text},
            timeout=httpx.Timeout(30.0),
        )
        resp.raise_for_status()
        data = resp.json()
        return "".join(part[0] for part in data[0] if part and part[0])

    joined = "\n".join(t.replace("\n", " ") for t in lines)
    try:
        out = (await one(joined)).split("\n")
        if len(out) == len(lines):
            return out
    except Exception as exc:
        log.warning("Google Translate (gộp) lỗi: %s", exc)
    results = []
    for t in lines:
        try:
            results.append(await one(t))
        except Exception:
            results.append("")
    return results


# ============================================================================ định dạng phụ đề
def _ts_srt(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _ts_ass(t: float) -> str:
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360_000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _to_srt(cues: list[dict]) -> str:
    blocks = [f"{i}\n{_ts_srt(c['start'])} --> {_ts_srt(c['end'])}\n{c['text']}\n" for i, c in enumerate(cues, 1)]
    return "\n".join(blocks)


def _to_ass(cues: list[dict], w: int, h: int, bar_h: int) -> str:
    total_h = h + bar_h
    font = _font_size(w, h)
    margin_lr = round(w * 0.05)
    if bar_h:
        # Chữ trắng nằm trong dải đen bên dưới video, không che chữ gốc
        margin_v = max(4, round(font * 0.35))
        style = (
            f"Style: Default,{FONT_NAME},{font},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,"
            f"-1,0,0,0,100,100,0,0,1,{max(1, font // 18)},0,2,{margin_lr},{margin_lr},{margin_v},1"
        )
    else:
        # Chữ đè lên video, có nền đen mờ phía sau cho dễ đọc
        margin_v = round(h * 0.06)
        style = (
            f"Style: Default,{FONT_NAME},{font},&H00FFFFFF,&H000000FF,&H80000000,&H80000000,"
            f"-1,0,0,0,100,100,0,0,3,{max(2, font // 8)},0,2,{margin_lr},{margin_lr},{margin_v},1"
        )
    header = (
        "[Script Info]\nScriptType: v4.00+\nWrapStyle: 0\nScaledBorderAndShadow: yes\n"
        f"PlayResX: {w}\nPlayResY: {total_h}\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"{style}\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = []
    for c in cues:
        text = c["text"].replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", "\\N")
        lines.append(f"Dialogue: 0,{_ts_ass(c['start'])},{_ts_ass(c['end'])},Default,,0,0,0,,{text}")
    return header + "\n".join(lines) + "\n"
