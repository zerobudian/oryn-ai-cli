"""Real image parsing and bounded validation, independent of inference hardware."""
import base64
import hashlib
import hmac
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from budian.config import Config
from budian.vision import (BASE64_CHUNK, ImageBatch, ImageInputError, ImageLimitError,
                           decode_image, update_ascii, validate_inline)
from budian.video import (VideoBatch, VideoInputError, VideoLimitError, part_fps,
                          validate_fps, validate_inline as validate_video_inline,
                          validate_video)


def image_url(size=(8,8), color=(12,34,56), format='PNG'):
    data=io.BytesIO()
    Image.new('RGB',size,color).save(data,format=format)
    mime={'PNG':'png','JPEG':'jpeg','WEBP':'webp'}[format]
    return 'data:image/'+mime+';base64,'+base64.b64encode(data.getvalue()).decode('ascii')


def video_url(format='MP4', payload=None):
    if payload is None:
        payload = (b'\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2'
                   if format == 'MP4' else
                   b'\x1aE\xdf\xa3\x01\x00\x00\x00\x00\x00\x00\x1fB\x86\x81\x01'
                   b'B\xf7\x81\x01B\xf2\x81\x04B\xf3\x81\x08')
    mime = {'MP4': 'mp4', 'WEBM': 'webm'}[format]
    return 'data:video/' + mime + ';base64,' + base64.b64encode(payload).decode('ascii')



class ImageValidationTests(unittest.TestCase):
    def test_codec_allocation_failure_closes_materialized_image(self):
        data = io.BytesIO()
        Image.new('RGBA', (8, 8), (1, 2, 3, 4)).save(data, format='PNG')
        url = 'data:image/png;base64,' + base64.b64encode(data.getvalue()).decode()
        images = []
        def fail_conversion(image, *args, **kwargs):
            images.append(image)
            raise MemoryError('synthetic codec allocation failure')
        with patch.object(Image.Image, 'convert', fail_conversion):
            with self.assertRaises(MemoryError):
                decode_image(url, Config())
        self.assertEqual(len(images), 1)
        with self.assertRaises(ValueError):
            images[0].getpixel((0, 0))

    def test_chunk_boundaries_padding_and_limits_match_valid_reference(self):
        for size in (1,2,3,BASE64_CHUNK-1,BASE64_CHUNK,BASE64_CHUNK+1):
            data=b'x'*size
            url='data:image/png;base64,'+base64.b64encode(data).decode('ascii')
            self.assertEqual(validate_inline(url,size),size)
            with self.assertRaises(ImageLimitError):validate_inline(url,size-1)
        for payload in ('','!!!!','AAAA=AAA','====','AA=A','AAAA====','éAAA','AAA'):
            with self.subTest(payload=payload),self.assertRaises(ImageInputError):
                validate_inline('data:image/png;base64,'+payload,1024)
        middle='AAAA'*(BASE64_CHUNK//4-1)+'AA=='+'AAAA'
        with self.assertRaises(ImageInputError):validate_inline('data:image/png;base64,'+middle,BASE64_CHUNK)
        for url in ('https://example.invalid/image.png','file:///tmp/image.png','/tmp/image.png'):
            with self.assertRaises(ImageInputError):validate_inline(url,1024)

    def test_hmac_chunking_preserves_existing_uuid_bytes(self):
        url='data:image/png;base64,'+'A'*(BASE64_CHUNK*3)
        expected=hmac.new(b'session',url.encode(),hashlib.sha256).hexdigest()
        self.assertEqual(update_ascii(hmac.new(b'session',digestmod=hashlib.sha256),url).hexdigest(),expected)

    def test_real_png_jpeg_webp_and_declared_format_are_checked(self):
        for format in ('PNG','JPEG','WEBP'):
            image=decode_image(image_url(format=format),Config())
            self.assertEqual(image.size,(8,8))
            self.assertEqual(image.mode,'RGB')
            image.close()
        with self.assertRaises(ImageInputError):decode_image(image_url().replace('image/png','image/jpeg'),Config())
        with self.assertRaises(ImageInputError):decode_image('data:image/png;base64,AAAA',Config())

    def test_large_raster_rejected_before_pixel_load_and_no_global_pillow_override(self):
        before=Image.MAX_IMAGE_PIXELS
        for format in ('PNG','JPEG','WEBP'):
            url=image_url((16,16),format=format)
            with patch('PIL.Image.open',side_effect=AssertionError('must not enter an allocating codec')):
                with self.assertRaises(ImageLimitError):decode_image(url,Config(vision_max_image_pixels=64))
        self.assertEqual(Image.MAX_IMAGE_PIXELS,before)

    def test_request_local_dedup_keeps_occurrence_order_and_cleans_every_image(self):
        first,second=image_url(),image_url(color=(99,88,77))
        batch=ImageBatch(Config())
        with patch('budian.vision.decode_image',wraps=decode_image) as decode:
            batch.add(first);batch.add(second);batch.add(first)
            self.assertEqual(decode.call_count,2)
        self.assertEqual(len(batch.images),3)
        self.assertIs(batch.images[0],batch.images[2])
        self.assertIsNot(batch.images[0],batch.images[1])
        self.assertEqual(batch.total_pixels,192)
        image=batch.images[0]
        batch.close()
        self.assertEqual(batch.images,[])
        with self.assertRaises(ValueError):image.getpixel((0,0))

    def test_count_and_aggregate_pixels_include_duplicate_occurrences(self):
        for config in (Config(vision_max_images=1),Config(vision_max_total_pixels=100)):
            batch=ImageBatch(config)
            try:
                batch.add(image_url())
                with self.assertRaises(ImageLimitError):batch.add(image_url())
            finally:batch.close()

    def test_animated_input_is_rejected(self):
        buffer=io.BytesIO()
        images=[Image.new('RGB',(2,2),c) for c in ('red','blue')]
        images[0].save(buffer,format='PNG',save_all=True,append_images=images[1:],duration=50)
        url='data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()
        with self.assertRaises(ImageInputError):decode_image(url,Config())

    def test_remaining_request_pixel_budget_rejects_before_next_codec_allocation(self):
        batch=ImageBatch(Config(vision_max_total_pixels=64))
        first,second=image_url(),image_url(color=(99,88,77))
        try:
            batch.add(first)
            with patch('PIL.Image.open',side_effect=AssertionError('aggregate budget must fail before decode')):
                with self.assertRaises(ImageLimitError):batch.add(second)
        finally:batch.close()

    def test_invalid_vision_resource_options_fail_config_validation(self):
        for kwargs in ({'vision_max_images':True},{'vision_max_images':0},{'vision_max_image_bytes':0},
                       {'vision_max_image_pixels':-1},{'vision_max_total_pixels':2**100}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):Config(**kwargs).validate()

    def test_metal_load_budget_refresh_accounts_for_startup_allocations(self):
        from budian.mlx_backend import Engine
        config=Config()
        engine=Engine(config,{'memory_limit_bytes':16 << 30,'allocator_cache_limit_bytes':256 << 20})
        core=SimpleNamespace(metal=SimpleNamespace(is_available=lambda:True),
                             device_info=lambda:{'memory_size':32 << 30,'max_recommended_working_set_size':24 << 30},
                             set_memory_limit=lambda value:None,set_cache_limit=lambda value:None)
        engine.core=core
        import tempfile
        from pathlib import Path
        try:
            with tempfile.TemporaryDirectory() as root,patch.dict('sys.modules',{'psutil':SimpleNamespace(virtual_memory=lambda:SimpleNamespace(available=12 << 30))}):
                engine._configure_memory(Path(root))
            self.assertEqual(engine.memory['memory_limit_bytes'],4 << 30)
        finally:engine.executor.shutdown(wait=True)


class VideoValidationTests(unittest.TestCase):
    @staticmethod
    def size(url):
        return len(base64.b64decode(url.split(',', 1)[1]))

    def test_valid_mp4_and_webm_containers(self):
        for format in ('MP4', 'WEBM'):
            url = video_url(format)
            self.assertEqual(validate_video_inline(url, 1024), self.size(url))
        # The declared MIME must agree with the container magic.
        with self.assertRaises(VideoInputError):
            validate_video_inline(video_url('MP4').replace('video/mp4', 'video/webm'), 1024)
        for payload in (b'\x89PNG\r\n\x1a\n' + b'\0' * 16, b'GIF89a' + b'\0' * 16,
                        b'RIFF0000WEBP'):
            with self.subTest(payload=payload[:8]), self.assertRaises(VideoInputError):
                validate_video_inline(video_url('MP4', payload), 1024)

    def test_urls_paths_and_bad_base64_are_rejected(self):
        for url in ('https://example.invalid/video.mp4', 'file:///tmp/video.mp4',
                    '/tmp/video.mp4', 'videos/local.mp4'):
            with self.subTest(url=url), self.assertRaises(VideoInputError):
                validate_video_inline(url, 1024)
        for payload in ('', '!!!!', 'AAAA=AAA', '====', 'AA=A', 'AAAA====', 'éAAA', 'AAA'):
            with self.subTest(payload=payload), self.assertRaises(VideoInputError):
                validate_video_inline('data:video/mp4;base64,' + payload, 1024)
        middle = 'AAAA' * (BASE64_CHUNK // 4 - 1) + 'AA==' + 'AAAA'
        with self.assertRaises(VideoInputError):
            validate_video_inline('data:video/mp4;base64,' + middle, BASE64_CHUNK)

    def test_byte_limits(self):
        url = video_url()
        size = self.size(url)
        self.assertEqual(validate_video_inline(url, size), size)
        with self.assertRaises(VideoLimitError):
            validate_video_inline(url, size - 1)
        with self.assertRaises(VideoLimitError):
            validate_video(url, Config(vision_max_video_bytes=size), remaining_bytes=size - 1)

    def test_batch_count_total_and_dedup(self):
        first, second = video_url(), video_url('WEBM')
        with patch('budian.video.validate_inline', wraps=validate_video_inline) as validate:
            batch = VideoBatch(Config())
            batch.add(first)
            batch.add(second)
            batch.add(first)
            self.assertEqual(validate.call_count, 2)
        self.assertEqual(len(batch.urls), 3)
        self.assertEqual(batch.total_bytes, 2 * self.size(first) + self.size(second))
        batch = VideoBatch(Config(vision_max_videos=1))
        batch.add(first)
        with self.assertRaises(VideoLimitError):
            batch.add(second)
        size = self.size(first)
        batch = VideoBatch(Config(vision_max_total_video_bytes=size * 2 - 1))
        batch.add(first)
        with self.assertRaises(VideoLimitError):
            batch.add(first)  # duplicate occurrences still consume the total budget
        with self.assertRaises(VideoInputError):
            VideoBatch(Config()).add(['not', 'a', 'url'])

    def test_fps_bounds_conflicts_and_placements(self):
        self.assertEqual(validate_fps(1), 1)
        self.assertEqual(validate_fps(120), 120)
        self.assertEqual(validate_fps(2.5), 2.5)
        self.assertIsNone(validate_fps(None))
        for value in (0, 120.5, 121, True, '2', float('nan'), float('inf'), []):
            with self.subTest(value=value), self.assertRaises(VideoInputError):
                validate_fps(value)
        self.assertEqual(part_fps({'type': 'video_url', 'video_url': {'url': 'x', 'fps': 2}}), 2)
        self.assertEqual(part_fps({'type': 'video_url', 'video_url': 'x', 'fps': 3}), 3)
        self.assertEqual(part_fps({'type': 'video_url',
                                   'video_url': {'url': 'x', 'fps': 4}, 'fps': 4}), 4)
        with self.assertRaises(VideoInputError):
            part_fps({'type': 'video_url', 'video_url': {'url': 'x', 'fps': 2}, 'fps': 3})
        with self.assertRaises(VideoInputError):
            part_fps({'type': 'video_url', 'video_url': {'url': 'x', 'fps': 0}})

    def test_invalid_video_resource_options_fail_config_validation(self):
        for kwargs in ({'vision_max_videos': True}, {'vision_max_videos': 0},
                       {'vision_max_video_bytes': 0}, {'vision_max_video_bytes': 2**100},
                       {'vision_max_total_video_bytes': -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Config(**kwargs).validate()
