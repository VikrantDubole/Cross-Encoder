
import json
import torch

from pathlib import Path
from torch.utils.data import DataLoader
from sentence_transformers import CrossEncoder, InputExample


# Resolve paths relative to the project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
OUTPUT_DIR = PROJECT_DIR / "models" / "fine_tuned_cross_encoder"

TRAIN_FILE = PROJECT_DIR / "data" / "train.json"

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


if __name__ == "__main__":

    print("Loading training data...")
    train_examples = load_examples(TRAIN_FILE)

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

    model.fit(
        train_dataloader=train_dataloader,
        epochs=EPOCHS,
        warmup_steps=warmup_steps,
        optimizer_params={"lr": 2e-5},
        show_progress_bar=True
    )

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
