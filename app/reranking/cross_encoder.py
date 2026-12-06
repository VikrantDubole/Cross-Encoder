
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder


class CrossEncoderReranker:

    def __init__(self):
        project_dir = Path(__file__).resolve().parents[1]

        model_path = (
            project_dir
            / "models"
            / "fine_tuned_cross_encoder"
        )

        if not model_path.exists():
            raise FileNotFoundError(
                f"Fine-tuned model not found: {model_path}"
            )

        self.model = CrossEncoder(
            str(model_path),
            max_length=256,
            device="cuda" if torch.cuda.is_available() else "cpu"
        )

        print(f"Loaded fine-tuned Cross-Encoder: {model_path}")

    def rerank(self, question, documents, top_k=5):

        pairs = [
            (question, doc.page_content)
            for doc in documents
        ]

        scores = self.model.predict(
            pairs,
            batch_size=4
        )

        ranked = sorted(
            zip(documents, scores),
            key=lambda item: item[1],
            reverse=True
        )

        return [
            doc for doc, score in ranked[:top_k]
        ]
