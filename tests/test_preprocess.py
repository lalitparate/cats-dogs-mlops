import os
import tempfile
from PIL import Image
from src.preprocess import preprocess_and_save_image


def test_preprocess_and_save_image():
    with tempfile.TemporaryDirectory() as tmpdir:
        input_path = os.path.join(tmpdir, "input.jpg")
        output_path = os.path.join(tmpdir, "output.jpg")

        image = Image.new("RGB", (500, 300), color="red")
        image.save(input_path)

        preprocess_and_save_image(input_path, output_path, img_size=(224, 224))

        assert os.path.exists(output_path)

        processed = Image.open(output_path)
        assert processed.size == (224, 224)
        assert processed.mode == "RGB"

