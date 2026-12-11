"""Classification metrics and confusion-matrix reporting."""

from __future__ import annotations

import re
from typing import Any

from . import config


def report(y_true: Any, y_pred: Any, name: str) -> dict[str, Any]:
    """Report binary occupancy metrics and save a labeled confusion matrix.

    Labels follow the project convention: 0 = empty and 1 = occupied. The
    scalar precision, recall, and F1 values use occupied as the positive class.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
        precision_score,
        recall_score,
    )

    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string")

    true_values = np.asarray(y_true)
    predicted_values = np.asarray(y_pred)
    if true_values.ndim != 1 or predicted_values.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional")
    if true_values.size == 0:
        raise ValueError("cannot evaluate an empty test set")
    if true_values.shape != predicted_values.shape:
        raise ValueError(
            f"y_true and y_pred must have matching shapes, got "
            f"{true_values.shape} and {predicted_values.shape}"
        )
    if not set(np.unique(true_values).tolist()).issubset({0, 1}):
        raise ValueError("y_true must contain only labels 0 (empty) and 1 (occupied)")
    if not set(np.unique(predicted_values).tolist()).issubset({0, 1}):
        raise ValueError("y_pred must contain only labels 0 (empty) and 1 (occupied)")

    true_values = true_values.astype(np.int8, copy=False)
    predicted_values = predicted_values.astype(np.int8, copy=False)

    matrix = confusion_matrix(true_values, predicted_values, labels=[0, 1])
    class_precision, class_recall, class_f1, class_support = (
        precision_recall_fscore_support(
            true_values,
            predicted_values,
            labels=[0, 1],
            average=None,
            zero_division=0,
        )
    )
    per_class = {
        label: {
            "precision": float(class_precision[index]),
            "recall": float(class_recall[index]),
            "f1": float(class_f1[index]),
            "support": int(class_support[index]),
        }
        for index, label in enumerate(("empty", "occupied"))
    }

    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._-")
    if not safe_name:
        safe_name = "evaluation"
    figure_path = config.RESULTS / "figures" / f"confusion_{safe_name}.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Empty", "Occupied"],
        yticklabels=["Empty", "Occupied"],
        xlabel="Predicted label",
        ylabel="Actual label",
        title=f"Confusion matrix: {name}",
    )
    threshold = matrix.max() / 2.0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(int(matrix[row, column])),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    try:
        figure.savefig(figure_path, dpi=150)
    finally:
        plt.close(figure)

    result = {
        "accuracy": float(accuracy_score(true_values, predicted_values)),
        "precision": float(
            precision_score(true_values, predicted_values, pos_label=1, zero_division=0)
        ),
        "recall": float(
            recall_score(true_values, predicted_values, pos_label=1, zero_division=0)
        ),
        "f1": float(f1_score(true_values, predicted_values, pos_label=1, zero_division=0)),
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
        "confusion_matrix_path": str(figure_path),
    }

    print(f"\n{name}")
    print(f"Accuracy:  {result['accuracy']:.4f}")
    print(f"Precision (occupied): {result['precision']:.4f}")
    print(f"Recall (occupied):    {result['recall']:.4f}")
    print(f"F1 (occupied):        {result['f1']:.4f}")
    print("\nPer-class metrics:")
    print("Class      Precision  Recall  F1      Support")
    for label, metrics in per_class.items():
        print(
            f"{label.capitalize():<10}"
            f"{metrics['precision']:>9.4f}"
            f"{metrics['recall']:>8.4f}"
            f"{metrics['f1']:>8.4f}"
            f"{metrics['support']:>10}"
        )
    print("\nConfusion matrix (rows = actual; columns = predicted):")
    print("                  Empty  Occupied")
    print(f"Actual empty      {matrix[0, 0]:>5}  {matrix[0, 1]:>8}")
    print(f"Actual occupied   {matrix[1, 0]:>5}  {matrix[1, 1]:>8}")
    print(f"\nConfusion matrix figure: {figure_path}")

    return result
