"""Tiện ích chung: lọc URL từ text chia sẻ, nhận diện nền tảng, giải link rút gọn."""
from __future__ import annotations

import re
from urllib.parse import urlparse

import httpx

from .errors import ExtractError

MOBILE_UA = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.5 Mobile/15E148 Safari/604.1"
)
DESKTOP_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# Ký tự thường dính ngay sau URL trong text chia sẻ của Douyin/Bilibili
_TRAILING_JUNK = ".,;:!?)]}>'\"，。！？；：、）】》」』…"
_URL_RE = re.compile(r"https?://[^\s<>\"'，。！？；、）】《》「」『』]+", re.IGNORECASE)

DOUYIN_HOSTS = ("douyin.com", "iesdouyin.com", "amemv.com", "snssdk.com")
BILIBILI_HOSTS = ("bilibili.com", "b23.tv", "bili2233.cn")


def host_matches(host: str, suffixes: tuple[str, ...]) -> bool:
    host = (host or "").lower().split(":")[0]
    return any(host == s or host.endswith("." + s) for s in suffixes)


def detect_platform(url: str) -> str | None:
    host = urlparse(url).hostname or ""
    if host_matches(host, DOUYIN_HOSTS):
        return "douyin"
    if host_matches(host, BILIBILI_HOSTS):
        return "bilibili"
    return None


def extract_url(text: str) -> str:
    """Lấy URL Douyin/Bilibili sạch từ đoạn text chia sẻ hỗn hợp.

    Ví dụ: "4.89 copy@ 03/24 abc:/ Xem video https://v.douyin.com/iRNBho6/ mở Douyin"
    -> "https://v.douyin.com/iRNBho6/"
    """
    if not text or not text.strip():
        raise ExtractError(400, "EMPTY_INPUT", "Vui lòng nhập link hoặc đoạn text chia sẻ.")

    text = text.strip()
    candidates = [m.group(0).rstrip(_TRAILING_JUNK) for m in _URL_RE.finditer(text)]

    # Trường hợp người dùng dán link thiếu "https://", ví dụ "v.douyin.com/xxxx/"
    if not candidates:
        bare = re.search(
            r"(?:[\w-]+\.)*(?:douyin\.com|iesdouyin\.com|bilibili\.com|b23\.tv)/[^\s，。！？]*",
            text,
            re.IGNORECASE,
        )
        if bare:
            candidates = ["https://" + bare.group(0).rstrip(_TRAILING_JUNK)]

    for url in candidates:
        if detect_platform(url):
            return url

    # Người dùng chỉ dán mã BV
    bv = re.search(r"\b(BV[0-9A-Za-z]{10})\b", text)
    if bv:
        return f"https://www.bilibili.com/video/{bv.group(1)}"

    if candidates:
        raise ExtractError(
            422,
            "UNSUPPORTED_PLATFORM",
            "Link không thuộc Douyin hoặc Bilibili. Ứng dụng chỉ hỗ trợ 2 nền tảng này.",
        )
    raise ExtractError(400, "NO_URL_FOUND", "Không tìm thấy link hợp lệ trong nội dung đã dán.")


async def resolve_redirects(client: httpx.AsyncClient, url: str, max_hops: int = 8) -> str:
    """Theo dõi redirect thủ công (v.douyin.com, b23.tv...) và trả về URL đích cuối cùng.

    Đi từng bước để dừng ngay khi đã tới một URL đủ thông tin (tránh tải trang nặng).
    """
    current = url
    for _ in range(max_hops):
        try:
            resp = await client.get(current, follow_redirects=False)
        except httpx.HTTPError as exc:
            raise ExtractError(502, "NETWORK_ERROR", f"Không kết nối được tới {urlparse(current).hostname}: {exc}") from exc

        if resp.status_code in (301, 302, 303, 307, 308):
            location = resp.headers.get("location")
            if not location:
                break
            current = str(httpx.URL(current).join(location))
            continue
        if resp.status_code == 404:
            raise ExtractError(404, "LINK_DEAD", "Link không tồn tại hoặc đã hết hạn.")
        break
    return current
