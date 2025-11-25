"""
utils.py
Helper utilities: plotting training curves, saving model, small evaluation helpers.
"""

import os
from typing import Any, Dict
import matplotlib.pyplot as plt
import numpy as np
import json
import tensorflow as tf


def plot_history(history: tf.keras.callbacks.History, out_path: str) -> None:
    """
    Save training/validation accuracy & loss plots to out_path (PNG).
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    h = history.history
    epochs = range(1, len(h.get("loss", [])) + 1)

    plt.figure(figsize=(12, 5))

    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs, h.get("accuracy", []), label="train_acc")
    plt.plot(epochs, h.get("val_accuracy", []), label="val_acc")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs, h.get("loss", []), label="train_loss")
    plt.plot(epochs, h.get("val_loss", []), label="val_loss")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_model_and_history(
    model: tf.keras.Model, history: tf.keras.callbacks.History, out_dir: str
) -> Dict[str, str]:
    """
    Save trained model (Keras format) and history JSON. Returns paths.
    """
    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, "pneumonia_model.keras")
    history_path = os.path.join(out_dir, "training_history.json")

    # Save model
    model.save(model_path, save_format="keras")

    # Save history
    with open(history_path, "w") as f:
        json.dump(history.history, f, indent=2)

    return {"model": model_path, "history": history_path}


def top_k_predictions(model: tf.keras.Model, images: np.ndarray, k: int = 3):
    """
    Returns top-k predicted class indices and probabilities for each image.
    images: numpy array (N, H, W, C), pixel values in [0,1] (normalized)
    """
    probs = model.predict(images, verbose=0)
    topk_idx = probs.argsort(axis=1)[:, ::-1][:, :k]
    topk_probs = np.take_along_axis(probs, topk_idx, axis=1)
    return topk_idx, topk_probs