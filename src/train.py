import os
import mlflow
import mlflow.tensorflow
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 5
DATA_DIR = "data/processed"
MODEL_DIR = "models"
REPORT_DIR = "reports"


def ensure_dirs():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    os.makedirs("mlruns", exist_ok=True)


def get_datasets():
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        os.path.join(DATA_DIR, "train"),
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary"
    ).prefetch(tf.data.AUTOTUNE)

    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        os.path.join(DATA_DIR, "val"),
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary"
    ).prefetch(tf.data.AUTOTUNE)

    test_ds = tf.keras.preprocessing.image_dataset_from_directory(
        os.path.join(DATA_DIR, "test"),
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        shuffle=False
    ).prefetch(tf.data.AUTOTUNE)

    return train_ds, val_ds, test_ds


def build_model():
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
    ])

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(224, 224, 3)),
        data_augmentation,
        tf.keras.layers.Rescaling(1./255),

        tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


def plot_curves(history):
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="train_acc")
    plt.plot(history.history["val_accuracy"], label="val_acc")
    plt.legend()
    plt.title("Accuracy")

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="train_loss")
    plt.plot(history.history["val_loss"], label="val_loss")
    plt.legend()
    plt.title("Loss")

    plt.tight_layout()
    plot_path = os.path.join(REPORT_DIR, "loss_accuracy_curve.png")
    plt.savefig(plot_path)
    plt.close()
    return plot_path


def evaluate_and_log(model, test_ds):
    y_true = []
    y_pred = []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        preds = (preds > 0.5).astype(int).flatten()
        y_pred.extend(preds.tolist())
        y_true.extend(labels.numpy().astype(int).flatten().tolist())

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=["cat", "dog"], output_dict=False)

    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    cm_path = os.path.join(REPORT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path)
    plt.close()

    report_path = os.path.join(REPORT_DIR, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(report)

    return cm_path, report_path


def main():
    ensure_dirs()
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("cats_dogs_classification")

    train_ds, val_ds, test_ds = get_datasets()

    with mlflow.start_run():
        mlflow.log_param("img_size", IMG_SIZE)
        mlflow.log_param("batch_size", BATCH_SIZE)
        mlflow.log_param("epochs", EPOCHS)
        mlflow.log_param("optimizer", "adam")
        mlflow.log_param("loss", "binary_crossentropy")

        model = build_model()

        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=EPOCHS
        )

        test_loss, test_acc = model.evaluate(test_ds, verbose=1)
        mlflow.log_metric("test_loss", float(test_loss))
        mlflow.log_metric("test_accuracy", float(test_acc))

        model_path = os.path.join(MODEL_DIR, "model.keras")
        model.save(model_path)

        curve_path = plot_curves(history)
        cm_path, report_path = evaluate_and_log(model, test_ds)

        mlflow.log_artifact(model_path)
        mlflow.log_artifact(curve_path)
        mlflow.log_artifact(cm_path)
        mlflow.log_artifact(report_path)
        mlflow.tensorflow.log_model(model, artifact_path="model")

        print(f"Training complete. Model saved to {model_path}")


if __name__ == "__main__":
    main()

