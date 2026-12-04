from typing import List, Optional

from pydantic import BaseModel, Field


class ExtractRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=4000, description="Link hoặc đoạn text chia sẻ từ app")


class SubtitleRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=4000)
    # "bar": thêm dải đen bên dưới video và đặt phụ đề trong đó (không che chữ gốc)
    # "overlay": phụ đề đè lên phần dưới video
    mode: str = Field("bar", pattern="^(bar|overlay)$")


class ExtractResponse(BaseModel):
    platform: str                      # "douyin" | "bilibili"
    id: str                            # aweme_id hoặc BV id
    title: str
    thumbnail: Optional[str] = None
    author: Optional[str] = None
    duration: Optional[float] = None   # giây
    video_url: Optional[str] = None    # MP4 có tiếng, không watermark, chất lượng cao nhất lấy được
    audio_url: Optional[str] = None    # Nhạc nền / audio track
    audio_ext: Optional[str] = None    # "mp3" | "m4a"
    quality: Optional[str] = None      # mô tả chất lượng, ví dụ "1080P"
    images: List[str] = []             # Douyin dạng bài ảnh (note)
    source: str = "native"             # "native" | "yt-dlp"
    # Đường dẫn tương đối trên chính backend để app tải file (đã gắn đúng Referer/User-Agent,
    # có Content-Length để hiển thị %). App chỉ cần ghép API_BASE_URL + path.
    video_download_path: Optional[str] = None
    audio_download_path: Optional[str] = None
    image_download_paths: List[str] = []
