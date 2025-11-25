#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
import tensorflow as tf

try:
    from dataloader import get_image_datasets
except:
    from .dataloader import get_image_datasets

try:
    from model import build_model
except:
    from .model import build_model

try:
    from utils import save_model_and_history, plot_history
except:
    from .utils import save_model_and_history, plot_history


def safe_set_optimizer_lr(optimizer, lr):
    try:
        lr_val = float(lr) if isinstance(lr, str) else lr
    except:
        lr_val = lr

    try:
        if hasattr(optimizer.learning_rate, "assign"):
            optimizer.learning_rate.assign(lr_val)
        else:
            tf.keras.backend.set_value(optimizer.learning_rate, float(lr_val))
    except:
        optimizer.learning_rate = lr_val


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output-dir", default="./artifacts")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--learning-rate", type=str, default="1e-4")
    p.add_argument("--backbone", type=str, default="efficientnetb0")
    p.add_argument("--base-trainable", action="store_true")
    p.add_argument("--checkpoint-interval", type=int, default=1)
    return p.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.output_dir).resolve()

    print("📚 Loading datasets...")
    train_ds, val_ds = get_image_datasets(
        str(data_dir),
        img_size=args.img_size,
        batch_size=args.batch_size
    )

    # Detect num classes
    labels_one_hot = False
    for _, y in train_ds.take(1):
        if y.ndim == 2:
            labels_one_hot = True
            num_classes = int(y.shape[-1])
        else:
            num_classes = int(tf.reduce_max(y).numpy()) + 1
        break

    print(f"Detected classes: {num_classes}")

    print("🧠 Building model...")
    model = build_model(
        input_shape=(args.img_size, args.img_size, 3),
        num_classes=num_classes,
        backbone=args.backbone,
        base_trainable=args.base_trainable,
    )

    print("⚙️ Compiling...")
    if labels_one_hot:
        loss = "categorical_crossentropy"
    else:
        loss = "sparse_categorical_crossentropy"

    opt = tf.keras.optimizers.Adam()
    model.compile(optimizer=opt, loss=loss, metrics=["accuracy"])

    print(f"🔧 Setting LR to {args.learning_rate}")
    safe_set_optimizer_lr(model.optimizer, args.learning_rate)

    print("🚀 Training...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        verbose=2
    )

    out_dir.mkdir(exist_ok=True, parents=True)
    save_model_and_history(model, history, str(out_dir))

    print("Done! 🎉")


if __name__ == "__main__":
    main()