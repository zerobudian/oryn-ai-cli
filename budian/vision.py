"""Bounded inline-image handling; no URLs, filesystem paths or global image cache."""
import base64
import binascii
import io
import struct

PREFIXES = {'data:image/png;base64,': 'PNG', 'data:image/jpeg;base64,': 'JPEG',
            'data:image/webp;base64,': 'WEBP'}
BASE64_CHUNK = 64 * 1024  # A multiple of four; decoded validation buffers stay bounded.


class ImageInputError(ValueError):
    status_code = 400


class ImageLimitError(ImageInputError):
    status_code = 413


def framing(url, max_bytes):
    if not isinstance(url, str):
        raise ImageInputError('images must be inline Base64 PNG/JPEG/WebP')
    prefix = next((p for p in PREFIXES if url.startswith(p)), None)
    if prefix is None:
        raise ImageInputError('images must be inline Base64 PNG/JPEG/WebP')
    size = len(url) - len(prefix)
    if not size or size % 4:
        raise ImageInputError('invalid image Base64')
    padding = int(url[-1] == '=') + int(url[-2] == '=')
    decoded = size // 4 * 3 - padding
    if decoded > max_bytes:
        raise ImageLimitError('encoded image exceeds configured byte limit')
    return len(prefix), PREFIXES[prefix], decoded


def decoded_chunks(url, max_bytes):
    offset, _, expected = framing(url, max_bytes)
    actual = 0
    for start in range(offset, len(url), BASE64_CHUNK):
        end = min(start + BASE64_CHUNK, len(url))
        chunk = url[start:end]
        if end < len(url) and '=' in chunk:
            raise ImageInputError('invalid image Base64 padding')
        try:
            data = base64.b64decode(chunk, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ImageInputError('invalid image Base64') from exc
        actual += len(data)
        if actual > max_bytes:
            raise ImageLimitError('encoded image exceeds configured byte limit')
        yield data
    if actual != expected or not actual:
        raise ImageInputError('invalid image Base64 length')


def validate_inline(url, max_bytes):
    return sum(len(chunk) for chunk in decoded_chunks(url, max_bytes))


def image_dimensions(source, format):
    """Read dimensions before invoking a codec that may allocate a frame canvas."""
    source.seek(0)
    header = source.read(32)
    if format == 'PNG' and len(header) >= 24 and header[:8] == b'\x89PNG\r\n\x1a\n' and header[12:16] == b'IHDR':
        return struct.unpack('>II', header[16:24])
    if format == 'WEBP' and len(header) >= 25 and header[:4] == b'RIFF' and header[8:12] == b'WEBP':
        kind = header[12:16]
        if kind == b'VP8X' and len(header) >= 30:
            if header[20] & 2:
                raise ImageInputError('animated images are unsupported')
            return int.from_bytes(header[24:27], 'little') + 1, int.from_bytes(header[27:30], 'little') + 1
        if kind == b'VP8L' and header[20] == 0x2f:
            bits = int.from_bytes(header[21:25], 'little')
            return (bits & 0x3fff) + 1, ((bits >> 14) & 0x3fff) + 1
        if kind == b'VP8 ' and len(header) >= 30 and header[23:26] == b'\x9d\x01\x2a':
            width, height = struct.unpack('<HH', header[26:30])
            return width & 0x3fff, height & 0x3fff
    if format == 'JPEG' and header[:2] == b'\xff\xd8':
        source.seek(2)
        while True:
            if source.read(1) != b'\xff':
                break
            marker = source.read(1)
            while marker == b'\xff':
                marker = source.read(1)
            if not marker or marker in (b'\x00', b'\xd9', b'\xda'):
                break
            if marker[0] in {*range(0xd0, 0xd9), 0x01}:
                continue
            size = source.read(2)
            if len(size) != 2:
                break
            length = int.from_bytes(size, 'big')
            if length < 2:
                break
            if marker[0] in {0xc0, 0xc1, 0xc2, 0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf}:
                frame = source.read(5)
                if len(frame) != 5 or length < 8:
                    break
                height, width = struct.unpack('>HH', frame[1:5])
                return width, height
            source.seek(length - 2, 1)
    raise ImageInputError('invalid or unsupported image header')


def decode_image(url, config, remaining_pixels=None):
    """Materialize one RGB raster; validate dimensions before decoding its pixels."""
    from PIL import Image, ImageOps, UnidentifiedImageError
    _, expected_format, _ = framing(url, config.vision_max_image_bytes)
    source, image = io.BytesIO(), None
    try:
        for chunk in decoded_chunks(url, config.vision_max_image_bytes):
            source.write(chunk)
        width, height = image_dimensions(source, expected_format)
        if width <= 0 or height <= 0 or width * height > config.vision_max_image_pixels:
            raise ImageLimitError('image exceeds configured pixel limit')
        if remaining_pixels is not None and width * height > remaining_pixels:
            raise ImageLimitError('request exceeds configured total pixel limit')
        source.seek(0)
        image = Image.open(source)
        if image.format != expected_format:
            raise ImageInputError('image bytes do not match the declared format')
        if image.width <= 0 or image.height <= 0 or image.width * image.height > config.vision_max_image_pixels:
            raise ImageLimitError('image exceeds configured pixel limit')
        if image.size != (width, height):
            raise ImageInputError('image header and codec dimensions disagree')
        if getattr(image, 'n_frames', 1) != 1:
            raise ImageInputError('animated images are unsupported')
        image.load()
        if image.getexif().get(274, 1) != 1:
            oriented = ImageOps.exif_transpose(image)
            image.close()
            image = oriented
        if image.mode != 'RGB':
            converted = image.convert('RGB')
            image.close()
            image = converted
        image.info.clear()
        result, image = image, None
        return result
    except (ImageInputError, Image.DecompressionBombError, UnidentifiedImageError, OSError, ValueError) as exc:
        if isinstance(exc, ImageInputError):
            raise
        raise ImageInputError('invalid or unsupported image data') from exc
    finally:
        try:
            if image is not None:
                image.close()
        finally:
            source.close()


class ImageBatch:
    """Decode duplicates once within a request; keep every occurrence and position."""
    def __init__(self, config):
        self.config = config
        self.images = []
        self._decoded = {}
        self.total_pixels = 0

    def add(self, url):
        if len(self.images) >= self.config.vision_max_images:
            raise ImageLimitError('request exceeds configured image count')
        if url not in self._decoded:
            self._decoded[url] = decode_image(url, self.config, self.config.vision_max_total_pixels - self.total_pixels)
        image = self._decoded[url]
        pixels = image.width * image.height
        if self.total_pixels + pixels > self.config.vision_max_total_pixels:
            raise ImageLimitError('request exceeds configured total pixel limit')
        self.total_pixels += pixels
        self.images.append(image)

    def close(self):
        for image in self._decoded.values():
            image.close()
        self._decoded.clear()
        self.images.clear()


def update_ascii(digest, value):
    """Byte-identical HMAC/SHA input without one full-size ASCII allocation."""
    for start in range(0, len(value), BASE64_CHUNK):
        digest.update(value[start:start + BASE64_CHUNK].encode('ascii'))
    return digest
