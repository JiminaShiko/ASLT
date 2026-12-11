import io
import unittest
from unittest.mock import patch

from config.cloudinary import upload_to_cloudinary


class FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return b'{"secure_url":"https://example.test/video.mp4"}'


class CloudinaryUploadTests(unittest.TestCase):
    @patch("config.cloudinary.urllib.request.urlopen", return_value=FakeResponse())
    @patch("config.cloudinary._get_cloudinary_config", return_value=("cloud", "key", "secret"))
    def test_video_upload_can_use_longer_timeout_without_changing_default(self, _config, urlopen):
        default_result = upload_to_cloudinary(io.BytesIO(b"default"))
        video_result = upload_to_cloudinary(
            io.BytesIO(b"video"),
            folder="profile_cover_video",
            filename="cover.mp4",
            resource_type="video",
            timeout=120,
        )

        self.assertEqual(default_result, "https://example.test/video.mp4")
        self.assertEqual(video_result, "https://example.test/video.mp4")
        self.assertEqual([call.kwargs["timeout"] for call in urlopen.call_args_list], [30, 120])


if __name__ == "__main__":
    unittest.main()
