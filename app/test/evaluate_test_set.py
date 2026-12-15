
import json
import torch
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path
from sentence_transformers import CrossEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# =====================================================
# CONFIGURATION
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

PRETRAINED_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

FINE_TUNED_MODEL = (
    PROJECT_DIR / "models" / "fine_tuned_cross_encoder"
)

TEST_FILE = PROJECT_DIR / "data" / "test.json"

OUTPUT_DIR = PROJECT_DIR / "results" / "test"

BATCH_SIZE = 4
MAX_LENGTH = 256
THRESHOLD = 0.5

METRICS = ["accuracy", "precision", "recall", "f1"]


# =====================================================
# LOAD TEST DATA
# =====================================================

def load_test_data():

    with open(TEST_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    pairs = [
        [item["question"], item["paragraph"]]
        for item in data
    ]

    labels = [
        int(item["label"])
        for item in data
    ]

    return pairs, labels


# =====================================================
# MODEL EVALUATION
# =====================================================

def evaluate_model(model_name, pairs, labels):

    print(f"\nEvaluating: {model_name}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = CrossEncoder(
        str(model_name),
        max_length=MAX_LENGTH,
        device=device
    )

    scores = model.predict(
        pairs,
        batch_size=BATCH_SIZE,
        show_progress_bar=True
    )

    predictions = [
        1 if score >= THRESHOLD else 0
        for score in scores
    ]

    results = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(
            precision_score(labels, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(labels, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(labels, predictions, zero_division=0)
        )
    }

    report = classification_report(
        labels,
        predictions,
        target_names=["Irrelevant", "Relevant"],
        zero_division=0
    )

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    )

    print(report)
    print("Confusion Matrix:\n", matrix)

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results, report, matrix


# =====================================================
# VISUALIZATION 1: METRIC COMPARISON
# =====================================================

def plot_metric_comparison(pretrained, fine_tuned):

    x = np.arange(len(METRICS))
    width = 0.35

    pretrained_values = [
        pretrained[m] for m in METRICS
    ]

    fine_tuned_values = [
        fine_tuned[m] for m in METRICS
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    bars1 = ax.bar(
        x - width / 2,
        pretrained_values,
        width,
        label="Pretrained",
    )

    bars2 = ax.bar(
        x + width / 2,
        fine_tuned_values,
        width,
        label="Fine-tuned",
    )

    ax.set_ylabel("Score")
    ax.set_title(
        "Pretrained vs Fine-Tuned Cross-Encoder - Test Set",
        fontsize=14
    )

    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in METRICS])

    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    ax.bar_label(bars1, fmt="%.3f", padding=3)
    ax.bar_label(bars2, fmt="%.3f", padding=3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "test_metric_comparison.png",
        dpi=300
    )

    plt.close()


# =====================================================
# VISUALIZATION 2: F1 COMPARISON
# =====================================================

def plot_f1_comparison(pretrained, fine_tuned):

    values = [
        pretrained["f1"],
        fine_tuned["f1"]
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        ["Pretrained", "Fine-tuned"],
        values,
        width=0.5
    )

    ax.set_title("F1 Score Comparison - Test Set")
    ax.set_ylabel("F1 Score")
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.3)

    ax.bar_label(bars, fmt="%.4f", padding=4)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "test_f1_comparison.png",
        dpi=300
    )

    plt.close()


# =====================================================
# VISUALIZATION 3: CONFUSION MATRICES
# =====================================================

def plot_confusion_matrices(pretrained_matrix, fine_tuned_matrix):

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    matrices = [
        (pretrained_matrix, "Pretrained Model"),
        (fine_tuned_matrix, "Fine-Tuned Model")
    ]

    for ax, (matrix, title) in zip(axes, matrices):

        image = ax.imshow(matrix, interpolation="nearest")

        ax.set_title(title)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(["Irrelevant", "Relevant"])
        ax.set_yticklabels(["Irrelevant", "Relevant"])

        for i in range(2):
            for j in range(2):

                ax.text(
                    j,
                    i,
                    str(matrix[i, j]),
                    ha="center",
                    va="center",
                    fontsize=13
                )

        fig.colorbar(image, ax=ax)

    fig.suptitle("Confusion Matrix Comparison - Test Set")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "test_confusion_matrices.png",
        dpi=300
    )

    plt.close()


# =====================================================
# VISUALIZATION 4: METRIC IMPROVEMENT
# =====================================================

def plot_metric_improvement(pretrained, fine_tuned):

    improvements = [
        (fine_tuned[m] - pretrained[m]) * 100
        for m in METRICS
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        [m.upper() for m in METRICS],
        improvements
    )

    ax.axhline(0, linewidth=1)

    ax.set_title("Fine-Tuning Improvement - Test Set")
    ax.set_ylabel("Change in Score (Percentage Points)")
    ax.grid(axis="y", alpha=0.3)

    ax.bar_label(
        bars,
        labels=[f"{v:+.2f} pp" for v in improvements],
        padding=3
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "test_metric_improvement.png",
        dpi=300
    )

    plt.close()


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 55)
    print("CROSS-ENCODER FINAL TEST SET EVALUATION")
    print("=" * 55)

    print("\nLoading test data...")

    pairs, labels = load_test_data()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Total test pairs:", len(pairs))
    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # Pretrained evaluation
    pretrained_results, pretrained_report, pretrained_matrix = (
        evaluate_model(
            PRETRAINED_MODEL,
            pairs,
            labels
        )
    )

    # Fine-tuned evaluation
    fine_tuned_results, fine_tuned_report, fine_tuned_matrix = (
        evaluate_model(
            FINE_TUNED_MODEL,
            pairs,
            labels
        )
    )

    # Print comparison
    print("\n========== FINAL TEST RESULTS ==========")

    print(
        f"{'Metric':<15}"
        f"{'Pretrained':<15}"
        f"{'Fine-tuned':<15}"
    )

    for metric in METRICS:

        print(
            f"{metric:<15}"
            f"{pretrained_results[metric]:<15.4f}"
            f"{fine_tuned_results[metric]:<15.4f}"
        )

    # Save numerical results
    comparison = {
        "evaluation_type": "Held-out test set",
        "pretrained_model": PRETRAINED_MODEL,
        "fine_tuned_model": str(FINE_TUNED_MODEL),
        "test_file": str(TEST_FILE),
        "test_pairs": len(pairs),
        "device": device,
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "threshold": THRESHOLD,
        "pretrained_results": pretrained_results,
        "fine_tuned_results": fine_tuned_results,
        "pretrained_confusion_matrix": pretrained_matrix.tolist(),
        "fine_tuned_confusion_matrix": fine_tuned_matrix.tolist()
    }

    with open(
        OUTPUT_DIR / "test_comparison.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(comparison, file, indent=4)

    # Save classification reports
    with open(
        OUTPUT_DIR / "test_classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write("PRETRAINED MODEL\n")
        file.write("=" * 40 + "\n")
        file.write(pretrained_report)

        file.write("\n\nFINE-TUNED MODEL\n")
        file.write("=" * 40 + "\n")
        file.write(fine_tuned_report)

    # Generate visualizations
    print("\nGenerating test result visualizations...")

    plot_metric_comparison(
        pretrained_results,
        fine_tuned_results
    )

    plot_f1_comparison(
        pretrained_results,
        fine_tuned_results
    )

    plot_confusion_matrices(
        pretrained_matrix,
        fine_tuned_matrix
    )

    plot_metric_improvement(
        pretrained_results,
        fine_tuned_results
    )

    print("\nEvaluation and visualization complete!")

    print("\nSaved files:")

    for file in sorted(OUTPUT_DIR.iterdir()):
        print(file)
