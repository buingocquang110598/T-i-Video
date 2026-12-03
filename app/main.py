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
    fetch_dash,
)
from .models import ExtractRequest, ExtractResponse
from .utils import DESKTOP_UA, MOBILE_UA, detect_platform, extract_url, host_matches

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
    yield
    await app.state.http.aclose()


app = FastAPI(title="Douyin & Bilibili Downloader API", version="1.0.0", lifespan=lifespan)

_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False,  # phải False khi dùng "*"
    allow_methods=["GET", "POST", "OPTIONS"],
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
    return {"status": "ok", "ffmpeg": bool(FFMPEG)}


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
    if data.video_url:
        use_merge = (
            extra is not None
            and FFMPEG is not None
            and extra.dash_video_url
            and extra.dash_audio_url
            and (extra.progressive_qn is None or (extra.dash_video_qn or 0) > extra.progressive_qn)
        )
        if use_merge:
            data.video_download_path = "/api/bilibili/merge?" + urlencode(
                {"bvid": extra.bvid, "cid": extra.cid, "name": safe_filename(data.title, "mp4")}
            )
            data.quality = QUALITY_NAMES.get(extra.dash_video_qn or 0, data.quality)
        else:
            data.video_download_path = proxy_path(data.video_url, data.platform, "video", data.title, "mp4")
    if data.audio_url:
        data.audio_download_path = proxy_path(
            data.audio_url, data.platform, "audio", data.title, data.audio_ext or "mp3"
        )
    data.image_download_paths = [
        proxy_path(img, data.platform, "image", f"{data.title}_{i + 1}", "jpg") for i, img in enumerate(data.images)
    ]
    return data


@app.get("/api/download")
async def download(
    request: Request,
    url: str = Query(..., description="Link media gốc"),
    platform: str = Query("douyin", pattern="^(douyin|bilibili)$"),
    kind: str = Query("video", pattern="^(video|audio|image)$"),
    name: str = Query("video.mp4", max_length=120),
):
    """Proxy stream file từ CDN về app, gắn header Referer/UA đúng và giữ Content-Length để app hiện %."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not host_matches(parsed.hostname or "", ALLOWED_MEDIA_HOSTS):
        raise ExtractError(400, "URL_NOT_ALLOWED", "Chỉ cho phép tải từ máy chủ của Douyin/Bilibili.")

    headers = upstream_headers(platform)
    if request.headers.get("range"):
        headers["Range"] = request.headers["range"]

    client = httpx.AsyncClient(
        timeout=httpx.Timeout(60.0, connect=15.0, read=60.0),
        follow_redirects=True,
        max_redirects=8,
        event_hooks={"request": [_block_private_redirect]},
    )
    try:
        upstream_req = client.build_request("GET", url, headers=headers)
        upstream = await client.send(upstream_req, stream=True)
    except httpx.HTTPError as exc:
        await client.aclose()
        raise ExtractError(502, "DOWNLOAD_FAILED", f"Không tải được file từ máy chủ gốc: {exc}") from exc

    if upstream.status_code >= 400:
        status = upstream.status_code
        await upstream.aclose()
        await client.aclose()
        if status in (403, 404, 410):
            raise ExtractError(410, "LINK_EXPIRED", "Link tải đã hết hạn, hãy bấm 'Lấy Video' lại.")
        raise ExtractError(502, "DOWNLOAD_FAILED", f"Máy chủ gốc trả lỗi HTTP {status}.")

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


@app.get("/api/bilibili/merge")
async def bilibili_merge(
    bvid: str = Query(..., pattern=r"^BV[0-9A-Za-z]{10}$"),
    cid: int = Query(..., gt=0),
    name: str = Query("video.mp4", max_length=120),
):
    """Ghép video DASH chất lượng cao nhất + audio thành 1 file MP4 (cần ffmpeg trên server)."""
    if not FFMPEG:
        raise ExtractError(501, "FFMPEG_MISSING", "Server chưa cài ffmpeg nên không ghép được video HD.")

    video_url, _, audio_url = await fetch_dash(app.state.http, bvid, cid)
    if not video_url or not audio_url:
        raise ExtractError(404, "NO_MEDIA", "Không lấy được luồng DASH để ghép.")

    hdr = bili_headers()
    header_str = "".join(f"{k}: {v}\r\n" for k, v in hdr.items() if k != "User-Agent")
    tmpdir = tempfile.mkdtemp(prefix="bili_")
    out_path = os.path.join(tmpdir, "out.mp4")
    cmd = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
        "-user_agent", DESKTOP_UA, "-headers", header_str, "-i", video_url,
        "-user_agent", DESKTOP_UA, "-headers", header_str, "-i", audio_url,
        "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-movflags", "+faststart", out_path,
    ]
    async with MERGE_SEMAPHORE:
        proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
        try:
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=int(os.getenv("MERGE_TIMEOUT", "600")))
        except asyncio.TimeoutError:
            proc.kill()
            shutil.rmtree(tmpdir, ignore_errors=True)
            raise ExtractError(504, "MERGE_TIMEOUT", "Ghép video quá lâu, hãy thử lại.")
    if proc.returncode != 0 or not os.path.exists(out_path):
        shutil.rmtree(tmpdir, ignore_errors=True)
        log.error("ffmpeg lỗi: %s", stderr.decode(errors="ignore")[:500])
        raise ExtractError(502, "MERGE_FAILED", "Ghép video thất bại.")

    return FileResponse(
        out_path,
        media_type="video/mp4",
        headers={"Content-Disposition": content_disposition(name)},
        background=BackgroundTask(shutil.rmtree, tmpdir, True),
    )
