
import json
import torch

from sentence_transformers import CrossEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

PRETRAINED_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
FINE_TUNED_MODEL = "models/fine_tuned_cross_encoder"

VALIDATION_FILE = "data/validation.json"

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

    labels = [int(item["label"]) for item in data]

    return pairs, labels


def evaluate_model(model_name, pairs, labels):
    print(f"\nEvaluating: {model_name}")

    model = CrossEncoder(
        model_name,
        max_length=MAX_LENGTH,
        device="cuda" if torch.cuda.is_available() else "cpu"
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

    print(classification_report(
        labels,
        predictions,
        target_names=["Irrelevant", "Relevant"],
        zero_division=0
    ))

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results


if __name__ == "__main__":

    print("Loading validation data...")
    pairs, labels = load_validation_data()

    print("Total validation pairs:", len(pairs))
    print("GPU:", torch.cuda.get_device_name(0)
          if torch.cuda.is_available() else "CPU")

    pretrained_results = evaluate_model(
        PRETRAINED_MODEL, pairs, labels
    )

    fine_tuned_results = evaluate_model(
        FINE_TUNED_MODEL, pairs, labels
    )

    print("\n========== MODEL COMPARISON ==========")

    print(f"{'Metric':<15} {'Pretrained':<15} {'Fine-tuned':<15}")

    for metric in ["accuracy", "precision", "recall", "f1"]:
        print(
            f"{metric:<15} "
            f"{pretrained_results[metric]:<15.4f} "
            f"{fine_tuned_results[metric]:<15.4f}"
        )

    print("\nEvaluation complete!")
