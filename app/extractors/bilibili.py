"""Bóc tách video Bilibili qua API công khai.

- /x/web-interface/view : tiêu đề, ảnh bìa, tác giả, danh sách phần (cid)
- /x/player/playurl fnval=1  : MP4 liền (có tiếng) -> tải thẳng về điện thoại được
- /x/player/playurl fnval=4048 : DASH (video và audio tách rời) -> audio m4a + video HD
Video Bilibili gốc không có watermark, logo chỉ là lớp phủ của trình phát web.

Không đăng nhập Bilibili thường chỉ cho MP4 liền tối đa 480P–720P.
Đặt biến môi trường BILIBILI_SESSDATA (cookie tài khoản của bạn) để lấy 1080P,
và cài ffmpeg trên server để ghép luồng DASH chất lượng cao nhất.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from urllib.parse import urlparse, urlunparse

import httpx

from ..errors import ExtractError
from ..models import ExtractResponse
from ..utils import DESKTOP_UA, resolve_redirects

API_VIEW = "https://api.bilibili.com/x/web-interface/view"
API_PLAY = "https://api.bilibili.com/x/player/playurl"

QUALITY_NAMES = {
    127: "8K", 126: "Dolby Vision", 125: "HDR", 120: "4K", 116: "1080P60",
    112: "1080P+", 80: "1080P", 74: "720P60", 64: "720P", 32: "480P", 16: "360P", 6: "240P",
}

BILI_HEADERS = {
    "User-Agent": DESKTOP_UA,
    "Referer": "https://www.bilibili.com/",
    "Origin": "https://www.bilibili.com",
}


def bili_headers() -> dict:
    headers = dict(BILI_HEADERS)
    sessdata = os.getenv("BILIBILI_SESSDATA", "").strip()
    if sessdata:
        headers["Cookie"] = f"SESSDATA={sessdata}"
    return headers


@dataclass
class BiliExtra:
    """Thông tin phụ để main.py quyết định cách tải (MP4 liền hay ghép DASH bằng ffmpeg)."""
    bvid: str
    cid: int
    progressive_qn: int | None
    dash_video_url: str | None
    dash_video_qn: int | None
    dash_audio_url: str | None


@dataclass
class BiliStreams:
    """Danh sách link ứng viên (đã sắp xếp: máy chủ chính trước, PCDN sau) cho từng loại luồng."""
    progressive: list[str] = field(default_factory=list)
    progressive_qn: int | None = None
    dash_video: list[str] = field(default_factory=list)
    dash_qn: int | None = None
    dash_audio: list[str] = field(default_factory=list)


# Máy chủ UPOS chính thức của Bilibili. Link PCDN (mcdn/szbdyd, cổng lạ) thường bị từ chối khi
# tải từ server đặt ngoài Trung Quốc -> đổi host sang các máy chủ này (cách BBDown --upos-host dùng).
OFFICIAL_UPOS_HOSTS = (
    "upos-sz-mirrorcos.bilivideo.com",
    "upos-sz-mirrorali.bilivideo.com",
    "upos-sz-mirrorhw.bilivideo.com",
)


def _is_pcdn(url: str) -> bool:
    netloc = urlparse(url).netloc.lower()
    return "mcdn.bilivideo" in netloc or "szbdyd.com" in netloc or ":" in netloc


def _swap_host(url: str, host: str) -> str:
    parts = urlparse(url)
    return urlunparse(("https", host, parts.path, parts.params, parts.query, parts.fragment))


def rank_candidates(urls: list[str]) -> list[str]:
    """Máy chủ chính trước -> bản PCDN đổi sang host chính -> PCDN gốc (cuối cùng)."""
    urls = [u for u in urls if u]
    ordered: list[str] = [u for u in urls if not _is_pcdn(u)]
    for u in urls:
        if _is_pcdn(u) and "/upgcxcode/" in u:
            ordered += [_swap_host(u, h) for h in OFFICIAL_UPOS_HOSTS]
    ordered += [u for u in urls if _is_pcdn(u)]
    seen: set[str] = set()
    return [u for u in ordered if not (u in seen or seen.add(u))]


def _urls_of(item: dict) -> list[str]:
    main = item.get("baseUrl") or item.get("base_url") or item.get("url")
    backups = item.get("backupUrl") or item.get("backup_url") or []
    return [main, *backups] if main else list(backups)


def _parse_ids(url: str) -> tuple[str | None, int | None, int]:
    bv = re.search(r"(BV[0-9A-Za-z]{10})", url)
    av = re.search(r"/av(\d+)", url, re.IGNORECASE)
    page = re.search(r"[?&]p=(\d+)", url)
    return (bv.group(1) if bv else None, int(av.group(1)) if av else None, int(page.group(1)) if page else 1)


def _check_code(payload: dict) -> None:
    code = payload.get("code", -1)
    if code == 0:
        return
    msg = payload.get("message") or ""
    if code in (-404, 62002, 62004, 62012):
        mapping = {
            -404: (404, "LINK_DEAD", "Video không tồn tại hoặc đã bị xóa."),
            62002: (403, "VIDEO_PRIVATE", "Video đang ở chế độ riêng tư/không hiển thị."),
            62004: (403, "VIDEO_REVIEWING", "Video đang được kiểm duyệt."),
            62012: (403, "VIDEO_PRIVATE", "Video chỉ tác giả mới xem được."),
        }
        status, err_code, text = mapping[code]
        raise ExtractError(status, err_code, text)
    if code in (-403, 87007, 87008):
        raise ExtractError(403, "ACCESS_DENIED", f"Video cần đăng nhập/trả phí để xem. ({msg})")
    if code == -412:
        raise ExtractError(429, "RATE_LIMITED", "Bilibili tạm chặn do gọi quá nhiều, thử lại sau ít phút.")
    raise ExtractError(502, "UPSTREAM_ERROR", f"Bilibili trả về lỗi {code}: {msg}")


async def _get_json(client: httpx.AsyncClient, url: str, params: dict) -> dict:
    try:
        resp = await client.get(url, params=params, headers=bili_headers())
    except httpx.HTTPError as exc:
        raise ExtractError(502, "NETWORK_ERROR", f"Không kết nối được Bilibili: {exc}") from exc
    if resp.status_code == 412:
        raise ExtractError(429, "RATE_LIMITED", "Bilibili tạm chặn IP server, thử lại sau.")
    try:
        payload = resp.json()
    except ValueError as exc:
        raise ExtractError(502, "UPSTREAM_ERROR", f"Bilibili trả về dữ liệu không hợp lệ (HTTP {resp.status_code}).") from exc
    _check_code(payload)
    return payload.get("data") or {}


async def get_streams(client: httpx.AsyncClient, bvid: str, cid: int) -> BiliStreams:
    """Lấy link mới (link Bilibili chỉ sống ~2 giờ). Gọi lại ngay trước mỗi lần tải."""
    out = BiliStreams()

    # MP4 liền (có tiếng)
    try:
        prog = await _get_json(
            client, API_PLAY, {"bvid": bvid, "cid": cid, "qn": 116, "fnval": 1, "fourk": 1, "high_quality": 1, "platform": "pc"}
        )
        durl = prog.get("durl") or []
        if durl:
            out.progressive = rank_candidates(_urls_of(durl[0]))
            out.progressive_qn = prog.get("quality")
    except ExtractError as exc:
        if exc.status_code in (403, 404):
            raise

    # DASH: video HD + audio
    try:
        data = await _get_json(client, API_PLAY, {"bvid": bvid, "cid": cid, "qn": 127, "fnval": 4048, "fourk": 1})
        dash = data.get("dash") or {}
        audios = list(dash.get("audio") or [])
        flac = (dash.get("flac") or {}).get("audio")
        if audios:
            best_audio = max(audios, key=lambda a: a.get("bandwidth", 0))
            out.dash_audio = rank_candidates(_urls_of(best_audio))
        elif flac:
            out.dash_audio = rank_candidates(_urls_of(flac))
        videos = list(dash.get("video") or [])
        if videos:
            # Độ phân giải cao nhất; cùng độ phân giải ưu tiên AVC/H.264 (codecid 7) để mọi điện thoại phát được
            best_video = max(videos, key=lambda v: (v.get("id", 0), v.get("codecid") == 7, v.get("bandwidth", 0)))
            out.dash_video = rank_candidates(_urls_of(best_video))
            out.dash_qn = best_video.get("id")
    except ExtractError:
        pass
    return out


async def extract_bilibili(client: httpx.AsyncClient, url: str) -> tuple[ExtractResponse, BiliExtra]:
    bvid, aid, page = _parse_ids(url)
    if not bvid and not aid:
        final_url = await resolve_redirects(client, url)
        bvid, aid, page = _parse_ids(final_url)
    if not bvid and not aid:
        if re.search(r"/bangumi/|/cheese/|/live\.|live\.bilibili", url):
            raise ExtractError(422, "UNSUPPORTED_CONTENT", "Chưa hỗ trợ phim bộ/khóa học/livestream của Bilibili.")
        raise ExtractError(400, "INVALID_BILIBILI_URL", "Không tìm thấy mã BV/av trong link Bilibili.")

    view = await _get_json(client, API_VIEW, {"bvid": bvid} if bvid else {"aid": aid})
    bvid = view.get("bvid") or bvid
    pages = view.get("pages") or []
    cid = view.get("cid")
    part_title = None
    if pages:
        idx = min(max(page, 1), len(pages)) - 1
        cid = pages[idx].get("cid", cid)
        if len(pages) > 1:
            part_title = pages[idx].get("part")
    if not cid:
        raise ExtractError(502, "PARSE_FAILED", "Không lấy được cid của video Bilibili.")

    streams = await get_streams(client, bvid, int(cid))
    video_url = streams.progressive[0] if streams.progressive else None
    progressive_qn = streams.progressive_qn
    dash_video = streams.dash_video[0] if streams.dash_video else None
    dash_qn = streams.dash_qn
    dash_audio = streams.dash_audio[0] if streams.dash_audio else None

    if not video_url and not dash_video:
        raise ExtractError(404, "NO_MEDIA", "Không lấy được luồng video (có thể cần đăng nhập hoặc trả phí).")

    title = view.get("title") or bvid
    if part_title:
        title = f"{title} - {part_title}"
    thumb = view.get("pic")
    if thumb and thumb.startswith("http://"):
        thumb = "https://" + thumb[len("http://"):]

    data = ExtractResponse(
        platform="bilibili",
        id=bvid,
        title=title,
        thumbnail=thumb,
        author=(view.get("owner") or {}).get("name"),
        duration=view.get("duration"),
        video_url=video_url or dash_video,
        audio_url=dash_audio,
        audio_ext="m4a" if dash_audio else None,
        quality=QUALITY_NAMES.get(progressive_qn or 0),
        source="native",
    )
    extra = BiliExtra(
        bvid=bvid,
        cid=int(cid),
        progressive_qn=progressive_qn,
        dash_video_url=dash_video,
        dash_video_qn=dash_qn,
        dash_audio_url=dash_audio,
    )
    return data, extra
