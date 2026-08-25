import io
import pytest
from PIL import Image


@pytest.fixture
def sample_image_bytes():
    image = Image.new("RGB", (300, 300), color="blue")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture
def invalid_file_bytes():
    return b"this is not an image"

