import argparse
import os
import random
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf


IMG_WIDTH = 30
IMG_HEIGHT = 30
NUM_CATEGORIES = 43
EPOCHS = 10
TEST_SIZE = 0.4
RANDOM_SEED = 42


def has_all_category_folders(root: Path) -> bool:
    """Return True if root contains all class folders 0..42."""
    return all((root / str(category)).is_dir() for category in range(NUM_CATEGORIES))


def resolve_data_dir(data_dir: str) -> Path:
    """
    Resolve dataset root that directly contains class folders 0..42.

    Supports both:
      - gtsrb/0..42
      - gtsrb/Train/0..42 (or gtsrb/train/0..42)
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    if has_all_category_folders(root):
        return root

    for child_name in ("Train", "train"):
        candidate = root / child_name
        if candidate.exists() and has_all_category_folders(candidate):
            print(f"Detected class folders under '{candidate}'.")
            return candidate

    raise ValueError(
        "Could not find class folders 0..42. "
        "Pass a directory that directly contains those folders, "
        "or a parent directory containing Train/train with those folders."
    )


def load_data(data_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Load image data from directory ``data_dir``.

    Expected structure:
      data_dir/
        0/
        1/
        ...
        42/
    """
    images: list[np.ndarray] = []
    labels: list[int] = []

    root = resolve_data_dir(data_dir)

    print("Loading data...")
    skipped = 0

    for category in range(NUM_CATEGORIES):
        category_dir = root / str(category)
        if not category_dir.exists():
            print(f"Warning: missing class folder '{category_dir}'.")
            continue

        for image_file in category_dir.iterdir():
            if not image_file.is_file():
                continue

            image = cv2.imread(str(image_file))
            if image is None:
                skipped += 1
                continue

            image = cv2.resize(image, (IMG_WIDTH, IMG_HEIGHT))
            image = image.astype("float32") / 255.0

            images.append(image)
            labels.append(category)

    if not images:
        raise ValueError("No images were loaded. Check dataset path and contents.")

    print(f"Data loaded. Total images: {len(images)} | Skipped: {skipped}")
    return np.array(images), np.array(labels)


def get_model() -> tf.keras.Model:
    """Create a CNN for traffic sign classification."""
    model = tf.keras.models.Sequential(
        [
            tf.keras.layers.Input(shape=(IMG_WIDTH, IMG_HEIGHT, 3)),
            tf.keras.layers.Conv2D(
                32, (3, 3), activation="relu"
            ),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.4),
            tf.keras.layers.Dense(NUM_CATEGORIES, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def print_data_checks(images: np.ndarray, labels: np.ndarray) -> None:
    """Print lightweight sanity checks for the loaded dataset."""
    unique, counts = np.unique(labels, return_counts=True)
    print(f"Image tensor shape: {images.shape}")
    print(f"Label tensor shape: {labels.shape}")
    print(f"Pixel range: [{images.min():.4f}, {images.max():.4f}]")
    print(f"Classes found: {len(unique)} / {NUM_CATEGORIES}")
    print("Sample class counts:")
    for cls, cnt in zip(unique[:10], counts[:10]):
        print(f"  Class {cls}: {cnt}")


def resolve_artifacts_dir(raw_artifacts_dir: str) -> Path:
    """Resolve and create artifacts directory if needed."""
    artifacts_dir = Path(raw_artifacts_dir).expanduser()
    if not artifacts_dir.is_absolute():
        artifacts_dir = (Path.cwd() / artifacts_dir).resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    return artifacts_dir


def save_training_curve(
    history: tf.keras.callbacks.History,
    artifacts_dir: Path,
) -> Path | None:
    """Save training/validation accuracy and loss curves."""
    if not history.history:
        return None

    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])
    accuracy = history.history.get("accuracy", [])
    val_accuracy = history.history.get("val_accuracy", [])
    if not loss:
        return None

    epochs_axis = list(range(1, len(loss) + 1))
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_axis, loss, marker="o", label="Train Loss")
    if val_loss:
        plt.plot(epochs_axis, val_loss, marker="o", label="Val Loss")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_axis, accuracy, marker="o", label="Train Acc")
    if val_accuracy:
        plt.plot(epochs_axis, val_accuracy, marker="o", label="Val Acc")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(alpha=0.3)
    plt.legend()

    plt.tight_layout()
    output_path = artifacts_dir / "training_history.png"
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    return output_path


def save_confusion_matrix_figure(cm: np.ndarray, artifacts_dir: Path) -> Path:
    """Render confusion matrix image."""
    plt.figure(figsize=(11, 10))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.tight_layout()
    output_path = artifacts_dir / "confusion_matrix.png"
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close()
    return output_path


def save_sample_predictions_figure(
    x_test: np.ndarray,
    y_test: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    artifacts_dir: Path,
    sample_count: int,
) -> Path | None:
    """Save a grid of random test samples with predicted labels."""
    if sample_count <= 0:
        return None

    total = len(y_test)
    sample_count = min(sample_count, total)
    indices = np.random.choice(total, size=sample_count, replace=False)

    cols = min(5, sample_count)
    rows = int(np.ceil(sample_count / cols))
    plt.figure(figsize=(3.2 * cols, 3 * rows))

    for i, idx in enumerate(indices, start=1):
        img_bgr = x_test[idx]
        img_rgb = img_bgr[..., ::-1]
        true_label = int(y_test[idx])
        pred_label = int(predictions[idx])
        conf = float(probabilities[idx][pred_label])
        ok = true_label == pred_label

        plt.subplot(rows, cols, i)
        plt.imshow(np.clip(img_rgb, 0, 1))
        plt.axis("off")
        plt.title(
            f"T:{true_label} P:{pred_label}\nconf={conf:.2f} {'OK' if ok else 'WRONG'}",
            fontsize=9,
        )

    plt.tight_layout()
    output_path = artifacts_dir / "sample_predictions.png"
    plt.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close()
    return output_path


def save_metrics_summary(
    artifacts_dir: Path,
    accuracy: float,
    cm: np.ndarray,
    epochs: int,
    data_count: int,
) -> Path:
    """Write a compact plain-text summary for README/reporting."""
    output_path = artifacts_dir / "metrics.txt"
    with output_path.open("w", encoding="utf-8") as f:
        f.write("Traffic Sign Recognition Metrics\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n")
        f.write(f"Images processed: {data_count}\n")
        f.write(f"Epochs: {epochs}\n")
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"Confusion matrix shape: {cm.shape}\n")
    return output_path


def inspect_random_samples(
    x_test: np.ndarray,
    y_test: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    sample_count: int,
) -> None:
    """Print a small random sample of true vs predicted labels."""
    if sample_count <= 0:
        return

    total = len(y_test)
    sample_count = min(sample_count, total)
    indices = np.random.choice(total, size=sample_count, replace=False)

    print("\nRandom test sample inspection:")
    for idx in indices:
        true_label = int(y_test[idx])
        pred_label = int(predictions[idx])
        confidence = float(probabilities[idx][pred_label])
        status = "OK" if true_label == pred_label else "WRONG"
        print(
            f"  idx={idx:5d} true={true_label:2d} pred={pred_label:2d} "
            f"conf={confidence:.3f} [{status}]"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a traffic sign classifier on GTSRB images."
    )
    parser.add_argument(
        "data_directory",
        help=(
            "Dataset directory. Either a folder with class folders 0..42, "
            "or a parent folder containing Train/train with class folders."
        ),
    )
    parser.add_argument(
        "model_filename",
        nargs="?",
        default=None,
        help="Optional output model path (e.g., model.h5).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help=f"Number of training epochs (default: {EPOCHS}).",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=5,
        help="How many random test samples to print (default: 5).",
    )
    parser.add_argument(
        "--artifacts-dir",
        default=str((Path(__file__).resolve().parent / "artifacts")),
        help="Directory where plots and metrics are saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tf.get_logger().setLevel("ERROR")

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)

    images, labels = load_data(args.data_directory)
    print_data_checks(images, labels)

    # Stratified split preserves class distribution in train/test.
    x_train, x_test, y_train, y_test = train_test_split(
        images,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=labels,
    )

    y_train = tf.keras.utils.to_categorical(y_train, NUM_CATEGORIES)
    y_test_one_hot = tf.keras.utils.to_categorical(y_test, NUM_CATEGORIES)

    print("Training model...")
    model = get_model()
    history = model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        validation_split=0.1,
        verbose=2,
    )

    print("Evaluating model...")
    _, accuracy = model.evaluate(x_test, y_test_one_hot, verbose=2)
    print(f"Model accuracy: {accuracy:.4f}")

    probabilities = model.predict(x_test, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    cm = confusion_matrix(y_test, predictions, labels=list(range(NUM_CATEGORIES)))
    print(f"Confusion matrix shape: {cm.shape}")
    print("Confusion matrix:")
    print(cm)
    artifacts_dir = resolve_artifacts_dir(args.artifacts_dir)

    curve_path = save_training_curve(history=history, artifacts_dir=artifacts_dir)
    confusion_fig_path = save_confusion_matrix_figure(cm=cm, artifacts_dir=artifacts_dir)
    sample_fig_path = save_sample_predictions_figure(
        x_test=x_test,
        y_test=y_test,
        predictions=predictions,
        probabilities=probabilities,
        artifacts_dir=artifacts_dir,
        sample_count=args.sample_count,
    )
    metrics_path = save_metrics_summary(
        artifacts_dir=artifacts_dir,
        accuracy=accuracy,
        cm=cm,
        epochs=args.epochs,
        data_count=len(images),
    )

    if curve_path:
        print(f"Saved training curve to: {curve_path}")
    print(f"Saved confusion matrix figure to: {confusion_fig_path}")
    if sample_fig_path:
        print(f"Saved sample predictions figure to: {sample_fig_path}")
    print(f"Saved metrics summary to: {metrics_path}")

    inspect_random_samples(
        x_test=x_test,
        y_test=y_test,
        predictions=predictions,
        probabilities=probabilities,
        sample_count=args.sample_count,
    )

    if args.model_filename:
        output_path = Path(args.model_filename)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(output_path)
        print(f"Model saved to {output_path}")


if __name__ == "__main__":
    main()
