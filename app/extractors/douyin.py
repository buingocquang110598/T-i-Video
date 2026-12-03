"""Bóc tách video Douyin không watermark.

Cách làm (không cần ký X-Bogus):
1. Giải link rút gọn v.douyin.com -> lấy aweme_id.
2. Mở trang chia sẻ mobile https://www.iesdouyin.com/share/video/<id>/ với User-Agent iPhone.
3. Trang này nhúng sẵn JSON `window._ROUTER_DATA` chứa toàn bộ thông tin video.
4. Link không watermark: dùng `play_addr.uri` gọi endpoint /aweme/v1/play/ (ratio=1080p),
   dự phòng bằng cách đổi `playwm` -> `play` trong url_list.
"""
from __future__ import annotations

import json
import re
from typing import Any

import httpx

from ..errors import ExtractError
from ..models import ExtractResponse
from ..utils import MOBILE_UA, resolve_redirects

_ID_PATTERNS = [
    r"/video/(\d{8,})",
    r"/note/(\d{8,})",
    r"/slides/(\d{8,})",
    r"[?&]modal_id=(\d{8,})",
    r"[?&]aweme_id=(\d{8,})",
    r"/share/(?:video|note|slides)/(\d{8,})",
]
_ROUTER_RE = re.compile(r"window\._ROUTER_DATA\s*=\s*(\{.*?\})\s*</script>", re.DOTALL)
_RENDER_RE = re.compile(r'<script id="RENDER_DATA" type="application/json">(.*?)</script>', re.DOTALL)

HEADERS = {
    "User-Agent": MOBILE_UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Referer": "https://www.douyin.com/",
}


def _find_aweme_id(url: str) -> str | None:
    for pattern in _ID_PATTERNS:
        m = re.search(pattern, url)
        if m:
            return m.group(1)
    return None


def _first(lst: Any) -> str | None:
    if isinstance(lst, list) and lst:
        return lst[0]
    return None


def _parse_item(html: str) -> dict:
    """Trả về dict item (video) từ HTML trang chia sẻ."""
    m = _ROUTER_RE.search(html)
    if m:
        data = json.loads(m.group(1))
        loader = data.get("loaderData", {})
        for key, value in loader.items():
            if not isinstance(value, dict) or "videoInfoRes" not in value:
                continue
            info = value["videoInfoRes"] or {}
            items = info.get("item_list") or []
            if items:
                return items[0]
            filters = info.get("filter_list") or []
            if filters:
                reason = filters[0].get("detail_msg") or filters[0].get("filter_reason") or ""
                raise ExtractError(
                    403,
                    "VIDEO_UNAVAILABLE",
                    f"Video riêng tư, đã bị xóa hoặc bị giới hạn. {reason}".strip(),
                )
    # Dự phòng: một số phiên bản trang dùng RENDER_DATA (URL-encoded JSON)
    m2 = _RENDER_RE.search(html)
    if m2:
        from urllib.parse import unquote

        data = json.loads(unquote(m2.group(1)))
        for value in data.values():
            if isinstance(value, dict):
                detail = value.get("aweme", {}).get("detail") if isinstance(value.get("aweme"), dict) else None
                if detail:
                    return detail
    raise ExtractError(
        502,
        "PARSE_FAILED",
        "Không đọc được dữ liệu video từ Douyin (có thể Douyin đã đổi cấu trúc trang).",
    )


def _no_watermark_url(video: dict) -> tuple[str | None, str | None]:
    play_addr = video.get("play_addr") or {}
    uri = play_addr.get("uri") or ""
    url_list = play_addr.get("url_list") or []

    if uri and not uri.startswith("http") and re.fullmatch(r"[0-9a-zA-Z]+", uri):
        hq = f"https://aweme.snssdk.com/aweme/v1/play/?video_id={uri}&ratio=1080p&line=0"
        return hq, "1080P (tối đa)"
    if url_list:
        return url_list[0].replace("/playwm/", "/play/"), None
    return None, None


async def extract_douyin(client: httpx.AsyncClient, url: str) -> ExtractResponse:
    aweme_id = _find_aweme_id(url)
    if not aweme_id:
        final_url = await resolve_redirects(client, url)
        aweme_id = _find_aweme_id(final_url)
    if not aweme_id:
        raise ExtractError(400, "INVALID_DOUYIN_URL", "Không tìm thấy ID video trong link Douyin.")

    share_url = f"https://www.iesdouyin.com/share/video/{aweme_id}/"
    try:
        resp = await client.get(share_url, headers=HEADERS, follow_redirects=True)
    except httpx.HTTPError as exc:
        raise ExtractError(502, "NETWORK_ERROR", f"Không kết nối được Douyin: {exc}") from exc
    if resp.status_code == 404:
        raise ExtractError(404, "LINK_DEAD", "Video Douyin không tồn tại.")
    if resp.status_code >= 400:
        raise ExtractError(502, "UPSTREAM_ERROR", f"Douyin trả về lỗi HTTP {resp.status_code}.")

    item = _parse_item(resp.text)

    video = item.get("video") or {}
    author = (item.get("author") or {}).get("nickname")
    title = (item.get("desc") or "").strip() or f"Douyin {aweme_id}"
    cover = _first((video.get("cover") or {}).get("url_list")) or _first(
        (video.get("origin_cover") or {}).get("url_list")
    )

    images: list[str] = []
    for img in item.get("images") or []:
        u = _first(img.get("url_list"))
        if u:
            images.append(u)

    video_url, quality = (None, None) if images else _no_watermark_url(video)

    music = item.get("music") or {}
    audio_url = _first((music.get("play_url") or {}).get("url_list"))
    if not audio_url:
        uri = (music.get("play_url") or {}).get("uri") or ""
        audio_url = uri if uri.startswith("http") else None
    audio_ext = "mp3" if audio_url and ".mp3" in audio_url.lower() else ("m4a" if audio_url else None)

    duration_ms = video.get("duration") or item.get("duration")
    if not video_url and not images:
        raise ExtractError(404, "NO_MEDIA", "Không tìm thấy luồng video trong bài đăng này.")

    if not cover and images:
        cover = images[0]

    return ExtractResponse(
        platform="douyin",
        id=aweme_id,
        title=title,
        thumbnail=cover,
        author=author,
        duration=(duration_ms / 1000) if duration_ms else None,
        video_url=video_url,
        audio_url=audio_url,
        audio_ext=audio_ext,
        quality=quality,
        images=images,
        source="native",
    )
