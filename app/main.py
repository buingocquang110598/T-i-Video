"""FastAPI backend: bóc tách & proxy tải video Douyin / Bilibili không watermark.

Chạy:  uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
"""
from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import re
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote, urlencode, urlparse

import httpx
from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

from .errors import ExtractError
from .extractors import (
    QUALITY_NAMES,
    bili_headers,
    extract_bilibili,
    extract_douyin,
    extract_with_ytdlp,
    get_streams,
)
from . import subtitle
from .models import ExtractRequest, ExtractResponse, SubtitleRequest
from .utils import MOBILE_UA, detect_platform, extract_url, host_matches

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("video-api")

FFMPEG = shutil.which("ffmpeg")
STATIC_DIR = Path(__file__).parent / "static"
MERGE_SEMAPHORE = asyncio.Semaphore(int(os.getenv("MAX_PARALLEL_MERGES", "2")))

# Chỉ cho phép proxy tới CDN của 2 nền tảng (tránh biến server thành open-proxy / SSRF)
ALLOWED_MEDIA_HOSTS = (
    # Douyin / ByteDance
    "snssdk.com", "amemv.com", "douyin.com", "iesdouyin.com", "douyinvod.com", "douyincdn.com",
    "douyinpic.com", "douyinstatic.com", "zjcdn.com", "bytecdn.cn", "byteimg.com", "bytedance.com",
    "pstatp.com", "ixigua.com", "bdurl.net",
    # Bilibili
    "bilivideo.com", "bilivideo.cn", "akamaized.net", "hdslb.com", "bilibili.com", "szbdyd.com",
)

# Mã lỗi cho phép thử lại bằng yt-dlp (lỗi "kỹ thuật", không phải lỗi do link/quyền riêng tư)
FALLBACK_CODES = {"PARSE_FAILED", "UPSTREAM_ERROR", "NETWORK_ERROR", "NO_MEDIA", "RATE_LIMITED"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http = httpx.AsyncClient(
        timeout=httpx.Timeout(20.0, connect=10.0),
        headers={"User-Agent": MOBILE_UA},
        follow_redirects=False,
    )
    log.info("ffmpeg: %s", FFMPEG or "KHÔNG có (Bilibili chỉ tải MP4 liền, không ghép HD)")
    log.info("Phụ đề tiếng Việt: %s", "BẬT" if subtitle.groq_key() else "TẮT (chưa có GROQ_API_KEY)")
    cleaner = asyncio.create_task(subtitle.cleanup_loop())
    yield
    cleaner.cancel()
    await app.state.http.aclose()


app = FastAPI(title="Douyin & Bilibili Downloader API", version="1.0.0", lifespan=lifespan)

_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False,  # phải False khi dùng "*"
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["Content-Length", "Content-Disposition", "Content-Range", "Accept-Ranges"],
)


# ----------------------------------------------------------------------------- lỗi
@app.exception_handler(ExtractError)
async def extract_error_handler(_: Request, exc: ExtractError):
    return JSONResponse(status_code=exc.status_code, content=exc.to_dict())


@app.exception_handler(RequestValidationError)
async def validation_handler(_: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=400,
        content={"error": {"code": "BAD_REQUEST", "message": "Dữ liệu gửi lên không hợp lệ. Cần JSON dạng {\"url\": \"...\"}."}},
    )


@app.exception_handler(Exception)
async def unhandled_handler(_: Request, exc: Exception):
    log.exception("Lỗi không mong muốn")
    return JSONResponse(status_code=500, content={"error": {"code": "INTERNAL_ERROR", "message": "Lỗi máy chủ, vui lòng thử lại."}})


# ----------------------------------------------------------------------------- helpers
def safe_filename(name: str, ext: str) -> str:
    name = re.sub(r"[\\/:*?\"<>|\r\n\t#%&{}$!'@+`=]", " ", name or "video")
    name = re.sub(r"\s+", " ", name).strip()[:60] or "video"
    return f"{name}.{ext}"


def content_disposition(filename: str) -> str:
    ascii_name = filename.encode("ascii", "ignore").decode() or "download"
    return f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(filename)}"


def proxy_path(media_url: str, platform: str, kind: str, name: str, ext: str) -> str:
    return "/api/download?" + urlencode(
        {"url": media_url, "platform": platform, "kind": kind, "name": safe_filename(name, ext)}
    )


def upstream_headers(platform: str) -> dict:
    if platform == "bilibili":
        return bili_headers()
    return {"User-Agent": MOBILE_UA, "Referer": "https://www.douyin.com/"}


def _is_private_host(host: str) -> bool:
    if host in ("localhost",) or host.endswith(".local") or host.endswith(".internal"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
    except ValueError:
        return False


async def _block_private_redirect(request: httpx.Request):
    if _is_private_host(request.url.host):
        raise httpx.RequestError("Redirect tới địa chỉ nội bộ bị chặn", request=request)


# ----------------------------------------------------------------------------- routes
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def web_app():
    """Giao diện web dùng trực tiếp trên điện thoại (PWA): mở bằng Safari/Chrome rồi 'Thêm vào màn hình chính'."""
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html", headers={"Cache-Control": "no-cache"})


@app.get("/manifest.webmanifest", include_in_schema=False)
async def manifest():
    return FileResponse(STATIC_DIR / "manifest.webmanifest", media_type="application/manifest+json")


@app.get("/health")
async def health():
    return {"status": "ok", "ffmpeg": bool(FFMPEG), "subtitle": bool(FFMPEG and subtitle.groq_key())}


@app.post("/api/extract", response_model=ExtractResponse)
async def extract(req: ExtractRequest):
    client: httpx.AsyncClient = app.state.http
    url = extract_url(req.url)
    platform = detect_platform(url)
    log.info("extract %s -> %s", platform, url)

    extra = None
    try:
        if platform == "douyin":
            data = await extract_douyin(client, url)
        else:
            data, extra = await extract_bilibili(client, url)
    except ExtractError as exc:
        if exc.code not in FALLBACK_CODES:
            raise
        log.warning("Parser gốc lỗi (%s), thử yt-dlp...", exc.code)
        try:
            data = await extract_with_ytdlp(url, platform)
        except ExtractError:
            raise exc  # báo lỗi gốc, dễ hiểu hơn

    # ---- Đường dẫn tải qua backend
    if data.platform == "bilibili" and extra is not None:
        # Bilibili: KHÔNG gửi link CDN cho app (hết hạn ~2 giờ, hay rơi vào PCDN bị chặn).
        # Thay vào đó app gọi endpoint lấy link mới + thử lần lượt các máy chủ ngay lúc tải.
        name_mp4 = safe_filename(data.title, "mp4")
        use_merge = (
            FFMPEG is not None
            and extra.dash_video_url
            and extra.dash_audio_url
            and (extra.progressive_qn is None or (extra.dash_video_qn or 0) > extra.progressive_qn)
        )
        if use_merge:
            data.video_download_path = "/api/bilibili/merge?" + urlencode({"bvid": extra.bvid, "cid": extra.cid, "name": name_mp4})
            data.quality = QUALITY_NAMES.get(extra.dash_video_qn or 0, data.quality)
        elif data.video_url:
            data.video_download_path = "/api/bilibili/stream?" + urlencode(
                {"bvid": extra.bvid, "cid": extra.cid, "kind": "video", "name": name_mp4}
            )
        if data.audio_url:
            data.audio_download_path = "/api/bilibili/stream?" + urlencode(
                {"bvid": extra.bvid, "cid": extra.cid, "kind": "audio", "name": safe_filename(data.title, data.audio_ext or "m4a")}
            )
    else:
        if data.video_url:
            data.video_download_path = proxy_path(data.video_url, data.platform, "video", data.title, "mp4")
        if data.audio_url:
            data.audio_download_path = proxy_path(
                data.audio_url, data.platform, "audio", data.title, data.audio_ext or "mp3"
            )
    data.image_download_paths = [
        proxy_path(img, data.platform, "image", f"{data.title}_{i + 1}", "jpg") for i, img in enumerate(data.images)
    ]
    return data


def _media_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(60.0, connect=10.0, read=60.0),
        follow_redirects=True,
        max_redirects=8,
        event_hooks={"request": [_block_private_redirect]},
    )


def _allowed(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in ("http", "https") and host_matches(parsed.hostname or "", ALLOWED_MEDIA_HOSTS)


async def proxy_first_working(
    candidates: list[str], platform: str, kind: str, name: str, range_header: str | None = None
) -> StreamingResponse:
    """Thử lần lượt từng link ứng viên, stream về link đầu tiên trả 200/206."""
    candidates = [u for u in candidates if _allowed(u)]
    if not candidates:
        raise ExtractError(400, "URL_NOT_ALLOWED", "Chỉ cho phép tải từ máy chủ của Douyin/Bilibili.")

    headers = upstream_headers(platform)
    if range_header:
        headers["Range"] = range_header

    client = _media_client()
    upstream = None
    last_status: int | None = None
    last_error: str | None = None
    for url in candidates:
        host = urlparse(url).netloc
        try:
            resp = await client.send(client.build_request("GET", url, headers=headers), stream=True)
        except httpx.HTTPError as exc:
            last_error = str(exc)
            log.warning("Tải lỗi mạng từ %s: %s", host, exc)
            continue
        if resp.status_code < 400:
            upstream = resp
            log.info("Tải %s %s từ %s (HTTP %s)", platform, kind, host, resp.status_code)
            break
        last_status = resp.status_code
        log.warning("CDN %s trả HTTP %s", host, resp.status_code)
        await resp.aclose()

    if upstream is None:
        await client.aclose()
        detail = f"HTTP {last_status}" if last_status else (last_error or "không phản hồi")
        if platform == "douyin" and last_status in (403, 404, 410):
            raise ExtractError(410, "LINK_EXPIRED", "Link tải đã hết hạn, hãy bấm 'Lấy Video' lại.")
        raise ExtractError(
            502,
            "DOWNLOAD_FAILED",
            f"Máy chủ {'Bilibili' if platform == 'bilibili' else 'Douyin'} từ chối cho tải ({detail}) "
            f"sau khi thử {len(candidates)} máy chủ. Thử lại sau ít phút.",
        )

    default_type = {"video": "video/mp4", "audio": "audio/mpeg" if name.endswith(".mp3") else "audio/mp4", "image": "image/jpeg"}[kind]
    ctype = upstream.headers.get("content-type", default_type)
    if not ctype or ctype.startswith(("application/octet-stream", "text/")):
        ctype = default_type

    resp_headers = {"Content-Disposition": content_disposition(name), "Accept-Ranges": "bytes"}
    for h in ("content-length", "content-range"):
        if h in upstream.headers:
            resp_headers[h.title()] = upstream.headers[h]

    async def close_all():
        await upstream.aclose()
        await client.aclose()

    return StreamingResponse(
        upstream.aiter_bytes(chunk_size=256 * 1024),
        status_code=upstream.status_code,
        media_type=ctype,
        headers=resp_headers,
        background=BackgroundTask(close_all),
    )


@app.get("/api/download")
async def download(
    request: Request,
    url: str = Query(..., description="Link media gốc"),
    platform: str = Query("douyin", pattern="^(douyin|bilibili)$"),
    kind: str = Query("video", pattern="^(video|audio|image)$"),
    name: str = Query("video.mp4", max_length=120),
):
    """Proxy stream file từ CDN về app, gắn header Referer/UA đúng và giữ Content-Length để app hiện %."""
    return await proxy_first_working([url], platform, kind, name, request.headers.get("range"))


@app.get("/api/bilibili/stream")
async def bilibili_stream(
    request: Request,
    bvid: str = Query(..., pattern=r"^BV[0-9A-Za-z]{10}$"),
    cid: int = Query(..., gt=0),
    kind: str = Query("video", pattern="^(video|audio)$"),
    name: str = Query("video.mp4", max_length=120),
):
    """Lấy link Bilibili MỚI ngay lúc tải rồi thử lần lượt máy chủ chính/dự phòng."""
    streams = await get_streams(app.state.http, bvid, cid)
    if kind == "video":
        candidates = streams.progressive or streams.dash_video
    else:
        candidates = streams.dash_audio
    if not candidates:
        raise ExtractError(404, "NO_MEDIA", "Bilibili không trả về luồng để tải (có thể cần đăng nhập).")
    return await proxy_first_working(candidates, "bilibili", kind, name, request.headers.get("range"))


async def _download_to_file(client: httpx.AsyncClient, candidates: list[str], headers: dict, path: str) -> None:
    last = "không phản hồi"
    for url in candidates:
        if not _allowed(url):
            continue
        try:
            async with client.stream("GET", url, headers=headers) as resp:
                if resp.status_code >= 400:
                    last = f"HTTP {resp.status_code}"
                    log.warning("CDN %s trả %s", urlparse(url).netloc, last)
                    continue
                with open(path, "wb") as fh:
                    async for chunk in resp.aiter_bytes(256 * 1024):
                        fh.write(chunk)
                return
        except httpx.HTTPError as exc:
            last = str(exc)
            log.warning("Tải lỗi mạng từ %s: %s", urlparse(url).netloc, exc)
    raise ExtractError(502, "DOWNLOAD_FAILED", f"Máy chủ Bilibili từ chối cho tải ({last}). Thử lại sau ít phút.")


@app.get("/api/bilibili/merge")
async def bilibili_merge(
    bvid: str = Query(..., pattern=r"^BV[0-9A-Za-z]{10}$"),
    cid: int = Query(..., gt=0),
    name: str = Query("video.mp4", max_length=120),
):
    """Tải video DASH chất lượng cao nhất + audio về server rồi ghép thành 1 file MP4 bằng ffmpeg."""
    streams = await get_streams(app.state.http, bvid, cid)
    if not FFMPEG or not streams.dash_video or not streams.dash_audio:
        # Không ghép được -> trả MP4 liền (chất lượng thấp hơn) thay vì báo lỗi
        if streams.progressive:
            return await proxy_first_working(streams.progressive, "bilibili", "video", name)
        raise ExtractError(404, "NO_MEDIA", "Không lấy được luồng video để tải.")

    tmpdir = tempfile.mkdtemp(prefix="bili_")
    v_path, a_path, out_path = (os.path.join(tmpdir, n) for n in ("v.m4s", "a.m4s", "out.mp4"))
    try:
        async with MERGE_SEMAPHORE:
            client = _media_client()
            try:
                hdr = bili_headers()
                await asyncio.gather(
                    _download_to_file(client, streams.dash_video, hdr, v_path),
                    _download_to_file(client, streams.dash_audio, hdr, a_path),
                )
            finally:
                await client.aclose()

            cmd = [
                FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", v_path, "-i", a_path,
                "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-movflags", "+faststart", out_path,
            ]
            proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
            try:
                _, stderr = await asyncio.wait_for(proc.communicate(), timeout=int(os.getenv("MERGE_TIMEOUT", "600")))
            except asyncio.TimeoutError:
                proc.kill()
                raise ExtractError(504, "MERGE_TIMEOUT", "Ghép video quá lâu, hãy thử lại.")
        if proc.returncode != 0 or not os.path.exists(out_path):
            log.error("ffmpeg lỗi: %s", stderr.decode(errors="ignore")[:500])
            raise ExtractError(502, "MERGE_FAILED", "Ghép video thất bại.")
    except ExtractError as exc:
        shutil.rmtree(tmpdir, ignore_errors=True)
        # Ghép HD lỗi -> thử trả MP4 liền
        if streams.progressive and exc.code in ("DOWNLOAD_FAILED", "MERGE_FAILED"):
            log.warning("Ghép HD lỗi (%s), chuyển sang MP4 liền", exc.code)
            return await proxy_first_working(streams.progressive, "bilibili", "video", name)
        raise
    except Exception:
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise

    for p in (v_path, a_path):
        try:
            os.remove(p)
        except OSError:
            pass
    return FileResponse(
        out_path,
        media_type="video/mp4",
        headers={"Content-Disposition": content_disposition(name)},
        background=BackgroundTask(shutil.rmtree, tmpdir, True),
    )


# ----------------------------------------------------------------------------- phụ đề tiếng Việt
@app.post("/api/subtitle")
async def subtitle_start(req: SubtitleRequest):
    """Bắt đầu tạo video Vietsub (chạy nền). Trả về job id để hỏi tiến độ."""
    job = subtitle.start_job(req.url, req.mode, FFMPEG)
    return job.public()


@app.get("/api/subtitle/{job_id}")
async def subtitle_status(job_id: str):
    return subtitle.get_job(job_id).public()


@app.delete("/api/subtitle/{job_id}")
async def subtitle_cancel(job_id: str):
    subtitle.cancel_job(job_id)
    return {"ok": True}


@app.get("/api/subtitle/{job_id}/video")
async def subtitle_video(job_id: str):
    job = subtitle.get_job(job_id)
    if job.status != "done" or not job.out_path or not os.path.exists(job.out_path):
        raise ExtractError(409, "NOT_READY", "Video phụ đề chưa xong hoặc đã hết hạn.")
    return FileResponse(
        job.out_path,
        media_type="video/mp4",
        headers={"Content-Disposition": content_disposition(safe_filename(job.title + " Vietsub", "mp4"))},
    )


@app.get("/api/subtitle/{job_id}/srt")
async def subtitle_srt(job_id: str):
    job = subtitle.get_job(job_id)
    if not job.srt_path or not os.path.exists(job.srt_path):
        raise ExtractError(409, "NOT_READY", "File phụ đề chưa xong hoặc đã hết hạn.")
    return FileResponse(
        job.srt_path,
        media_type="application/x-subrip",
        headers={"Content-Disposition": content_disposition(safe_filename(job.title + " Vietsub", "srt"))},
    )
