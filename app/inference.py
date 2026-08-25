import tensorflow as tf
from src.utils import load_image_from_bytes

MODEL_PATH = "models/model.keras"
model = tf.keras.models.load_model(MODEL_PATH)


def predict_image(image_bytes: bytes):
    image = load_image_from_bytes(image_bytes)
    pred = model.predict(image, verbose=0)[0][0]

    dog_prob = float(pred)
    cat_prob = float(1 - pred)

    label = "dog" if dog_prob > 0.5 else "cat"

    return {
        "label": label,
        "probabilities": {
            "cat": round(cat_prob, 4),
            "dog": round(dog_prob, 4)
        }
    }

