import sys
from pathlib import Path
from collections import Counter
import json

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.crag_types import Chunk, Config
from app.retrieval.grader import grade_chunk
def main():
    path = "eval/grader_gold.jsonl"
    cfg = Config(low_score_cutoff=-2.0)
    counts = Counter()
    confusion = Counter()

    with open(path, encoding="utf-8") as file:
        cases = [json.loads(line) for line in file if line.strip()]

    for i, case in enumerate(cases, 1):
        chunk = Chunk(
            id=str(i),
            text=case["context"],
            source="golden_set",
            rerank_score=0.0,
        )
        grade_chunk(case["question"], chunk, cfg)
        predicted = chunk.verdict.value
        expected = case["expected"]

        counts["total"] += 1
        counts["correct"] += predicted == expected
        confusion[(expected, predicted)] += 1

        print(f"{i:02d} expected={expected:10s} predicted={predicted:10s}")

    print(f"\nAccuracy: {counts['correct']}/{counts['total']}")
    print("\nConfusion counts (expected, predicted):")
    for key, count in sorted(confusion.items()):
        print(f"{key}: {count}")


if __name__ == "__main__":
    main()
