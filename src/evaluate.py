import tensorflow as tf
import numpy as np
from sklearn.metrics import accuracy_score, classification_report

MODEL_PATH = "models/model.h5"
TEST_DIR = "data/processed/test"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32


def main():
    model = tf.keras.models.load_model(MODEL_PATH)

    test_ds = tf.keras.preprocessing.image_dataset_from_directory(
        TEST_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        shuffle=False
    )

    y_true = []
    y_pred = []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        preds = (preds > 0.5).astype(int).flatten()
        y_pred.extend(preds.tolist())
        y_true.extend(labels.numpy().astype(int).flatten().tolist())

    print("Accuracy:", accuracy_score(y_true, y_pred))
    print(classification_report(y_true, y_pred, target_names=["cat", "dog"]))


if __name__ == "__main__":
    main()

