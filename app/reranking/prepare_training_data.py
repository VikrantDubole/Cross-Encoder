
from datasets import load_dataset
import json
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"

def prepare_pairs(dataset):
    pairs = []

    for item in dataset:
        question = item["question"]

        supporting_titles = set(
            item["supporting_facts"]["title"]
        )

        titles = item["context"]["title"]
        paragraphs = item["context"]["sentences"]

        for title, sentences in zip(titles, paragraphs):
            paragraph = " ".join(sentences)

            # A document is relevant if it contains
            # at least one supporting fact.
            label = 1 if title in supporting_titles else 0

            pairs.append({
                "question": question,
                "paragraph": paragraph,
                "label": label
            })

    return pairs


if __name__ == "__main__":

    print("Loading HotpotQA...")

    dataset = load_dataset(
        "hotpotqa/hotpot_qa",
        "distractor"
    )

    # Split by original questions, not generated pairs.
    train_examples = dataset["train"].select(range(4500))
    validation_examples = dataset["train"].select(range(4500, 5000))
    test_examples = dataset["validation"].select(range(500))

    print("Generating training pairs...")
    train_pairs = prepare_pairs(train_examples)

    print("Generating validation pairs...")
    validation_pairs = prepare_pairs(validation_examples)

    print("Generating test pairs...")
    test_pairs = prepare_pairs(test_examples)

    os.makedirs("data", exist_ok=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for filename, pairs in [
        ("train.json", train_pairs),
        ("validation.json", validation_pairs),
        ("test.json", test_pairs)
    ]:
        output_path = DATA_DIR / filename

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(pairs, file, ensure_ascii=False)

        print(f"Saved: {output_path}")

    print("\nData preparation complete!")
    print("Training pairs:", len(train_pairs))
    print("Validation pairs:", len(validation_pairs))
    print("Test pairs:", len(test_pairs))

    print("\nSample:")
    print(train_pairs[0])
