from PIL import Image
import io
import numpy as np
from src.utils import load_image_from_bytes


def test_load_image_from_bytes():
    image = Image.new("RGB", (300, 300), color="blue")
    img_buffer = io.BytesIO()
    image.save(img_buffer, format="JPEG")
    image_bytes = img_buffer.getvalue()

    arr = load_image_from_bytes(image_bytes)

    assert arr.shape == (1, 224, 224, 3)
    assert arr.min() >= 0.0
    assert arr.max() <= 1.0

