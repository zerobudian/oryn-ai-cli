"""Bounded inline-video handling; container magic only, never frame decoding."""
import base64
import binascii
import math

PREFIXES = {'data:video/mp4;base64,': 'MP4', 'data:video/webm;base64,': 'WEBM'}
BASE64_CHUNK = 64 * 1024  # A multiple of four; decoded validation buffers stay bounded.
HEADER_BYTES = 32
FPS_MIN, FPS_MAX = 1, 120


class VideoInputError(ValueError):
    status_code = 400


class VideoLimitError(VideoInputError):
    status_code = 413


def framing(url, max_bytes):
    if not isinstance(url, str):
        raise VideoInputError('videos must be inline Base64 MP4/WebM')
    prefix = next((p for p in PREFIXES if url.startswith(p)), None)
    if prefix is None:
        raise VideoInputError('videos must be inline Base64 MP4/WebM')
    size = len(url) - len(prefix)
    if not size or size % 4:
        raise VideoInputError('invalid video Base64')
    padding = int(url[-1] == '=') + int(url[-2] == '=')
    decoded = size // 4 * 3 - padding
    if decoded > max_bytes:
        raise VideoLimitError('encoded video exceeds configured byte limit')
    return len(prefix), PREFIXES[prefix], decoded


def decoded_chunks(url, max_bytes):
    offset, _, expected = framing(url, max_bytes)
    actual = 0
    for start in range(offset, len(url), BASE64_CHUNK):
        end = min(start + BASE64_CHUNK, len(url))
        chunk = url[start:end]
        if end < len(url) and '=' in chunk:
            raise VideoInputError('invalid video Base64 padding')
        try:
            data = base64.b64decode(chunk, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise VideoInputError('invalid video Base64') from exc
        actual += len(data)
        if actual > max_bytes:
            raise VideoLimitError('encoded video exceeds configured byte limit')
        yield data
    if actual != expected or not actual:
        raise VideoInputError('invalid video Base64 length')


def container_format(header, expected_format):
    """Reject URLs, images and other containers without parsing media frames."""
    if expected_format == 'MP4':
        if len(header) < 8 or header[4:8] != b'ftyp':
            raise VideoInputError('invalid or unsupported MP4 container')
        if int.from_bytes(header[:4], 'big') < 8:
            raise VideoInputError('invalid or unsupported MP4 container')
        return 'MP4'
    if expected_format == 'WEBM':
        if len(header) < 4 or header[:4] != b'\x1aE\xdf\xa3':
            raise VideoInputError('invalid or unsupported WebM container')
        return 'WEBM'
    raise VideoInputError('invalid or unsupported video container')


def validate_inline(url, max_bytes):
    """Stream-decode Base64 and verify only the declared container signature."""
    offset, expected_format, expected = framing(url, max_bytes)
    header = bytearray()
    actual = 0
    for chunk in decoded_chunks(url, max_bytes):
        if len(header) < HEADER_BYTES:
            header.extend(chunk[:HEADER_BYTES - len(header)])
        actual += len(chunk)
    if actual != expected:
        raise VideoInputError('invalid video Base64 length')
    container_format(header, expected_format)
    return actual


def validate_video(url, config, remaining_bytes=None):
    size = validate_inline(url, config.vision_max_video_bytes)
    if remaining_bytes is not None and size > remaining_bytes:
        raise VideoLimitError('request exceeds configured total video byte limit')
    return size


def validate_fps(value, label='fps'):
    if value is None:
        return None
    if type(value) not in {int, float} or not math.isfinite(value) or not FPS_MIN <= value <= FPS_MAX:
        raise VideoInputError(f'invalid {label}; expected a number from {FPS_MIN} to {FPS_MAX}')
    return value


def part_fps(part):
    """Validate the optional fps in either accepted placement and return it."""
    video = part.get('video_url')
    nested = video.get('fps') if isinstance(video, dict) else None
    top = part.get('fps')
    validate_fps(top, 'fps')
    validate_fps(nested, 'video_url.fps')
    if top is not None and nested is not None and top != nested:
        raise VideoInputError('conflicting video fps settings')
    return top if top is not None else nested


class VideoBatch:
    """Validate each distinct data URL once; count every occurrence for limits."""
    def __init__(self, config):
        self.config = config
        self.urls = []
        self._validated = {}
        self.total_bytes = 0

    def add(self, url):
        if len(self.urls) >= self.config.vision_max_videos:
            raise VideoLimitError('request exceeds configured video count')
        if not isinstance(url, str):
            raise VideoInputError('videos must be inline Base64 MP4/WebM')
        if url not in self._validated:
            self._validated[url] = validate_inline(url, self.config.vision_max_video_bytes)
        size = self._validated[url]
        if self.total_bytes + size > self.config.vision_max_total_video_bytes:
            raise VideoLimitError('request exceeds configured total video byte limit')
        self.total_bytes += size
        self.urls.append(url)
        return size
