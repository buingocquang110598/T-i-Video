"""Phương án dự phòng: dùng yt-dlp khi parser gốc thất bại.

yt-dlp cập nhật thường xuyên theo thay đổi của Douyin/Bilibili; nên chạy
`pip install -U yt-dlp` định kỳ. Có thể trỏ file cookies (định dạng Netscape)
qua biến môi trường YTDLP_COOKIES_FILE nếu Douyin đòi cookie mới.
"""
from __future__ import annotations

import os

from starlette.concurrency import run_in_threadpool

from ..errors import ExtractError
from ..models import ExtractResponse


def _pick_formats(info: dict) -> tuple[str | None, str | None, str | None, str | None]:
    formats = info.get("formats") or []

    def has_video(f):
        return f.get("vcodec") not in (None, "none")

    def has_audio(f):
        return f.get("acodec") not in (None, "none")

    muxed = [f for f in formats if has_video(f) and has_audio(f) and f.get("url") and f.get("protocol", "https").startswith("http")]
    audio_only = [f for f in formats if has_audio(f) and not has_video(f) and f.get("url")]

    video_url = quality = None
    if muxed:
        best = max(muxed, key=lambda f: ((f.get("height") or 0), (f.get("tbr") or 0)))
        video_url = best["url"]
        quality = f"{best.get('height')}P" if best.get("height") else None
    elif info.get("url") and has_video(info):
        video_url = info["url"]

    audio_url = audio_ext = None
    if audio_only:
        best_a = max(audio_only, key=lambda f: f.get("abr") or f.get("tbr") or 0)
        audio_url = best_a["url"]
        audio_ext = best_a.get("ext") or "m4a"
    return video_url, quality, audio_url, audio_ext


def _run(url: str) -> dict:
    import yt_dlp  # import muộn để server vẫn chạy nếu yt-dlp lỗi

    opts = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
        "socket_timeout": 20,
    }
    cookies = os.getenv("YTDLP_COOKIES_FILE")
    if cookies and os.path.exists(cookies):
        opts["cookiefile"] = cookies
    with yt_dlp.YoutubeDL(opts) as ydl:
        return ydl.extract_info(url, download=False)


async def extract_with_ytdlp(url: str, platform: str) -> ExtractResponse:
    try:
        info = await run_in_threadpool(_run, url)
    except Exception as exc:  # yt_dlp.utils.DownloadError và các lỗi khác
        text = str(exc)
        lower = text.lower()
        if "private" in lower or "login" in lower or "cookies" in lower:
            raise ExtractError(403, "VIDEO_UNAVAILABLE", "Video riêng tư hoặc cần đăng nhập/cookie để tải.") from exc
        if "404" in lower or "not found" in lower or "does not exist" in lower:
            raise ExtractError(404, "LINK_DEAD", "Video không tồn tại hoặc đã bị xóa.") from exc
        raise ExtractError(502, "EXTRACT_FAILED", f"Không bóc tách được video: {text[:300]}") from exc

    if info.get("_type") == "playlist" and info.get("entries"):
        info = next(iter(info["entries"]))

    video_url, quality, audio_url, audio_ext = _pick_formats(info)
    if not video_url:
        raise ExtractError(404, "NO_MEDIA", "Không tìm thấy luồng video có thể tải.")

    return ExtractResponse(
        platform=platform,
        id=str(info.get("id") or ""),
        title=info.get("title") or info.get("description") or "video",
        thumbnail=info.get("thumbnail"),
        author=info.get("uploader") or info.get("channel") or info.get("creator"),
        duration=info.get("duration"),
        video_url=video_url,
        audio_url=audio_url,
        audio_ext=audio_ext,
        quality=quality,
        source="yt-dlp",
    )
