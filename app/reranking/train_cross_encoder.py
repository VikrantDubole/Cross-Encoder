
import json
import torch

from pathlib import Path
from torch.utils.data import DataLoader
from sentence_transformers import CrossEncoder, InputExample
from sentence_transformers.cross_encoder.evaluation import (
    CrossEncoderClassificationEvaluator
)
import csv
import time

# Resolve paths relative to the project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
OUTPUT_DIR = PROJECT_DIR / "models" / "fine_tuned_cross_encoder"
TRAIN_FILE = PROJECT_DIR / "data" / "train.json"

VALIDATION_FILE = PROJECT_DIR / "data" / "validation.json"

TRAINING_RESULTS_DIR = PROJECT_DIR / "results" / "training"

TRACKED_MODEL_DIR = (
    PROJECT_DIR / "models" / "fine_tuned_cross_encoder_tracked"
)

BATCH_SIZE = 4
EPOCHS = 1
MAX_LENGTH = 256


def load_examples(path):
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return [
        InputExample(
            texts=[item["question"], item["paragraph"]],
            label=float(item["label"])
        )
        for item in data
    ]

def load_validation_data(path):
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    pairs = [
        [item["question"], item["paragraph"]]
        for item in data
    ]

    labels = [int(item["label"]) for item in data]

    return pairs, labels

if __name__ == "__main__":

    print("Loading training data...")
    train_examples = load_examples(TRAIN_FILE)
    print("Loading validation data...")
    validation_pairs, validation_labels = load_validation_data(
        VALIDATION_FILE
    )

    evaluator = CrossEncoderClassificationEvaluator(
        sentence_pairs=validation_pairs,
        labels=validation_labels,
        name="hotpotqa-validation"
    )

    TRAINING_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    training_history = []

    def training_callback(score, epoch, steps):
        training_history.append({
            "epoch": epoch,
            "steps": steps,
            "validation_score": score
        })

        print(
            f"Epoch: {epoch} | "
            f"Steps: {steps} | "
            f"Validation score: {score:.4f}"
        )

    print("Training pairs:", len(train_examples))

    print("Loading pretrained Cross-Encoder...")

    model = CrossEncoder(
        MODEL_NAME,
        num_labels=1,
        max_length=MAX_LENGTH,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    train_dataloader = DataLoader(
        train_examples,
        shuffle=True,
        batch_size=BATCH_SIZE
    )

    warmup_steps = int(len(train_dataloader) * EPOCHS * 0.1)

    print("Starting fine-tuning...")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Starting fine-tuning...")
    start_time = time.time()

    model.fit(
        train_dataloader=train_dataloader,
        evaluator=evaluator,
        epochs=EPOCHS,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": 2e-5},
        callback=training_callback,
        output_path=str(OUTPUT_DIR),
        save_best_model=True,
        show_progress_bar=True
    )

    training_duration = time.time() - start_time

    # Save validation history
    history_file = TRAINING_RESULTS_DIR / "training_history.csv"

    with open(history_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["epoch", "steps", "validation_score"]
        )
        writer.writeheader()
        writer.writerows(training_history)

    # Save training summary
    summary = {
        "model": MODEL_NAME,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "learning_rate": 2e-5,
        "training_duration_seconds": round(training_duration, 2),
        "validation_evaluations": len(training_history)
    }

    summary_file = TRAINING_RESULTS_DIR / "training_summary.json"

    with open(summary_file, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nTraining history saved:", history_file)
    print("Training summary saved:", summary_file)

    # Explicitly save the final fine-tuned model
    print("\nSaving fine-tuned model...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(str(OUTPUT_DIR))

    print("\nFine-tuning complete!")
    print("Saved model:", OUTPUT_DIR)

    # Verify that the model can be loaded again
    print("\nVerifying saved model...")

    saved_model = CrossEncoder(
        str(OUTPUT_DIR),
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    test_score = saved_model.predict([
        ("What is artificial intelligence?",
         "Artificial intelligence enables machines to perform tasks.")
    ])

    print("Model verification successful!")
    print("Test score:", test_score[0])
    print("Model files:", [f.name for f in OUTPUT_DIR.iterdir()])
