import json

from app.retrieval.vector_store import VectorStore
from app.retrieval.reranker import Reranker


RETRIEVAL_K = 5
RERANK_K = 3

RERANK_THRESHOLD = 2.0

TEST_CASES_PATH = "data/evaluation/retrieval_test_cases.json"


def load_test_cases():
    with open(TEST_CASES_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def evaluate():
    test_cases = load_test_cases()

    vector_store = VectorStore()
    reranker = Reranker()

    true_positive = 0
    true_negative = 0
    false_positive = 0
    false_negative = 0

    for index, test_case in enumerate(test_cases, start=1):

        question = test_case["question"]
        expected = test_case["expected"]

        search_results = vector_store.search(
            query=question,
            top_k=RETRIEVAL_K,
        )

        documents = search_results["documents"][0]
        metadatas = search_results["metadatas"][0]

        ranked_results = reranker.rerank(
            query=question,
            documents=documents,
            metadatas=metadatas,
            top_k=RERANK_K,
        )

        best_score = float(ranked_results[0][2])

        predicted = (
            "relevant"
            if best_score >= RERANK_THRESHOLD
            else "irrelevant"
        )

        if expected == "relevant" and predicted == "relevant":
            true_positive += 1

        elif expected == "irrelevant" and predicted == "irrelevant":
            true_negative += 1

        elif expected == "irrelevant" and predicted == "relevant":
            false_positive += 1

        elif expected == "relevant" and predicted == "irrelevant":
            false_negative += 1

        print("\n" + "=" * 70)
        print(f"TEST CASE {index}")
        print("=" * 70)
        print(f"Question : {question}")
        print(f"Expected : {expected}")
        print(f"Score    : {best_score:.4f}")
        print(f"Predicted: {predicted}")

    total = (
        true_positive
        + true_negative
        + false_positive
        + false_negative
    )

    accuracy = (
        (true_positive + true_negative) / total
        if total
        else 0
    )

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0
    )

    print("\n" + "=" * 70)
    print("CONFUSION MATRIX")
    print("=" * 70)

    print(
        f"""
                    Predicted
                 Relevant  Irrelevant
Actual Relevant     {true_positive:3d}        {false_negative:3d}
Actual Irrelevant   {false_positive:3d}        {true_negative:3d}
"""
    )

    print("=" * 70)
    print("EVALUATION METRICS")
    print("=" * 70)

    print(f"Threshold : {RERANK_THRESHOLD}")
    print(f"Total     : {total}")
    print(f"Accuracy  : {accuracy:.2%}")
    print(f"Precision : {precision:.2%}")
    print(f"Recall    : {recall:.2%}")
    print(f"F1 Score  : {f1:.2%}")


if __name__ == "__main__":
    evaluate()