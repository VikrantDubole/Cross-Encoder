
import os
import json
import matplotlib.pyplot as plt
import torch
from sentence_transformers import CrossEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
from pathlib import Path
PROJECT_DIR = Path(__file__).resolve().parents[1]

PRETRAINED_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
FINE_TUNED_MODEL = PROJECT_DIR / "models" / "fine_tuned_cross_encoder"
VALIDATION_FILE = PROJECT_DIR / "data" / "validation.json"
OUTPUT_DIR = PROJECT_DIR / "results"

OUTPUT_DIR = PROJECT_DIR / "results"
BATCH_SIZE = 4
MAX_LENGTH = 256
THRESHOLD = 0.5


def load_validation_data():
    with open(VALIDATION_FILE, "r", encoding="utf-8") as file:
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


def evaluate_model(model_name, pairs, labels):
    print(f"\nEvaluating: {model_name}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = CrossEncoder(
        model_name,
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
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(
            labels, predictions, zero_division=0
        ),
        "recall": recall_score(
            labels, predictions, zero_division=0
        ),
        "f1": f1_score(
            labels, predictions, zero_division=0
        )
    }

    report = classification_report(
        labels,
        predictions,
        target_names=["Irrelevant", "Relevant"],
        zero_division=0
    )

    print(report)

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results, report


if __name__ == "__main__":

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading validation data...")

    pairs, labels = load_validation_data()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Total validation pairs:", len(pairs))
    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # Evaluate pretrained model
    pretrained_results, pretrained_report = evaluate_model(
        PRETRAINED_MODEL,
        pairs,
        labels
    )

    # Evaluate fine-tuned model
    fine_tuned_results, fine_tuned_report = evaluate_model(
        FINE_TUNED_MODEL,
        pairs,
        labels
    )

    # Display comparison
    print("\n========== MODEL COMPARISON ==========")
    print(f"{'Metric':<15} {'Pretrained':<15} {'Fine-tuned':<15}")

    for metric in ["accuracy", "precision", "recall", "f1"]:
        print(
            f"{metric:<15} "
            f"{pretrained_results[metric]:<15.4f} "
            f"{fine_tuned_results[metric]:<15.4f}"
        )

    # Save comparison results
    comparison = {

    "pretrained_model": str(PRETRAINED_MODEL),
    "fine_tuned_model": str(FINE_TUNED_MODEL),
    "validation_file": str(VALIDATION_FILE),
        "validation_pairs": len(pairs),
        "device": device,
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "threshold": THRESHOLD,
        "pretrained_results": pretrained_results,
        "fine_tuned_results": fine_tuned_results
    }

    comparison_path = OUTPUT_DIR / "cross_encoder_comparison.json"

    with open(comparison_path, "w", encoding="utf-8") as file:
        json.dump(comparison, file, indent=4)

    # Save detailed classification reports
    report_path = OUTPUT_DIR / "cross_encoder_classification_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("PRETRAINED MODEL\n")
        file.write("==============================\n")
        file.write(pretrained_report)

        file.write("\n\nFINE-TUNED MODEL\n")
        file.write("==============================\n")
        file.write(fine_tuned_report)

    print("\nEvaluation complete!")
    print(f"Comparison saved to: {comparison_path}")
    print(f"Classification reports saved to: {report_path}")
    # Generate model comparison graphs
    metrics = ["accuracy", "precision", "recall", "f1"]

    pretrained_values = [
        pretrained_results[metric] for metric in metrics
    ]

    fine_tuned_values = [
        fine_tuned_results[metric] for metric in metrics
    ]

    # Graph 1: All evaluation metrics
    x = range(len(metrics))
    width = 0.35

    plt.figure(figsize=(10, 6))

    plt.bar(
        [i - width / 2 for i in x],
        pretrained_values,
        width,
        label="Pretrained"
    )

    plt.bar(
        [i + width / 2 for i in x],
        fine_tuned_values,
        width,
        label="Fine-tuned"
    )

    plt.xticks(list(x), [metric.upper() for metric in metrics])
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.title("Pretrained vs Fine-Tuned Cross-Encoder")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    metrics_graph_path = OUTPUT_DIR / "model_metrics_comparison.png"
    plt.savefig(metrics_graph_path, dpi=300)
    plt.close()

    # Graph 2: F1 comparison
    plt.figure(figsize=(7, 5))

    plt.bar(
        ["Pretrained", "Fine-tuned"],
        [pretrained_results["f1"], fine_tuned_results["f1"]]
    )

    plt.ylabel("F1 Score")
    plt.ylim(0, 1)
    plt.title("F1 Score Improvement")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    f1_graph_path = OUTPUT_DIR / "model_f1_comparison.png"
    plt.savefig(f1_graph_path, dpi=300)
    plt.close()

    print("\nGraphs saved:")
    print(metrics_graph_path)
    print(f1_graph_path)
