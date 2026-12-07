
import time
import re
import string
import pandas as pd

from app.baseline import dataset, answer_question, answer_question_reranked


def normalize_answer(text):
    """Normalize answers for HotpotQA evaluation."""
    text = text.lower()
    text = "".join(
        char for char in text
        if char not in string.punctuation
    )
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def calculate_exact_match(prediction, ground_truth):
    return int(
        normalize_answer(prediction) ==
        normalize_answer(ground_truth)
    )


def calculate_f1(prediction, ground_truth):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()

    common = set(prediction_tokens) & set(ground_truth_tokens)

    if not common:
        return 0.0

    common_count = sum(
        min(prediction_tokens.count(token), ground_truth_tokens.count(token))
        for token in common
    )

    precision = common_count / len(prediction_tokens)
    recall = common_count / len(ground_truth_tokens)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def evaluate_strategy(strategy_name, answer_function):

    results = []

    for index, sample in enumerate(dataset):

        question = sample["question"]
        expected_answer = sample["answer"]

        start_time = time.perf_counter()

        result = answer_function(question)

        latency = time.perf_counter() - start_time

        predicted_answer = result["answer"]

        results.append({
            "question_id": index,
            "strategy": strategy_name,
            "question": question,
            "expected_answer": expected_answer,
            "predicted_answer": predicted_answer,
            "exact_match": calculate_exact_match(
                predicted_answer, expected_answer
            ),
            "f1": calculate_f1(
                predicted_answer, expected_answer
            ),
            "latency_seconds": latency
        })

        print(
            f"[{strategy_name}] "
            f"{index + 1}/{len(dataset)} completed"
        )

    return results



def summarize_results(results):

    df = pd.DataFrame(results)

    summary = df.groupby("strategy").agg(
        exact_match=("exact_match", "mean"),
        answer_f1=("f1", "mean"),
        avg_latency=("latency_seconds", "mean")
    ).reset_index()

    summary["exact_match"] *= 100
    summary["answer_f1"] *= 100

    print("\n========== EXPERIMENT RESULTS ==========")
    print(summary.to_string(index=False))

    return summary


if __name__ == "__main__":

    # Warm up both models before measuring latency
    print("\n========== MODEL WARM-UP ==========")

    warmup_question = dataset[0]["question"]

    print("Warming up Ollama LLM...")
    answer_question(warmup_question)

    print("Warming up Fine-Tuned Cross-Encoder...")
    answer_question_reranked(warmup_question)

    print("Warm-up completed. Starting timed evaluation.")

    print("\n========== EXPERIMENT A ==========")
    results_a = evaluate_strategy(
        "Dense RAG",
        answer_question
    )

    print("\n========== EXPERIMENT B ==========")
    results_b = evaluate_strategy(
        "Dense + Fine-Tuned Cross-Encoder",
        answer_question_reranked
    )

    all_results = results_a + results_b

    summary = summarize_results(all_results)

    pd.DataFrame(all_results).to_csv(
        "experiment_results.csv",
        index=False
    )

    summary.to_csv(
        "experiment_summary.csv",
        index=False
    )

    print("\nEvaluation completed.")
    print("Results saved to CSV files.")

