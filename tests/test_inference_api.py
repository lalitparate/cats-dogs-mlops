from src.utils import load_image_from_bytes


def test_load_image_from_bytes_returns_normalized_array(sample_image_bytes):
    arr = load_image_from_bytes(sample_image_bytes)

    assert arr.shape == (1, 224, 224, 3)
    assert arr.min() >= 0.0
    assert arr.max() <= 1.0

