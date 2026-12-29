import json
import random
import re
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.doc_processing.shuffle_utils import (
    LETTER_IN_EXPLANATION,
    POSITION_DEPENDENT,
    shuffle_questions as _shared_shuffle_questions,
)

LETTERS = "ABCD"


def is_pinned(q):
    # return any(POSITION_DEPENDENT.search(text) for text in q["options"].values())
    return any(POSITION_DEPENDENT.search(str(text)) for text in q["options"].values())


def shuffle_questions(questions, seed=42):
    return _shared_shuffle_questions(questions, seed=seed)


def _shuffle_questions_legacy(questions, seed=42):
    rng = random.Random(seed)
    movable = [q for q in questions if not is_pinned(q)]

    # Balanced target positions: as even as possible, in random order
    targets = [LETTERS[i % 4] for i in range(len(movable))]
    rng.shuffle(targets)

    flagged = []
    for q, target in zip(movable, targets):
        old_correct = q["correct_answer"]
        correct_text = q["options"][old_correct]
        others = [q["options"][l] for l in LETTERS if l != old_correct]
        rng.shuffle(others)

        new_options, it = {}, iter(others)
        for letter in LETTERS:
            new_options[letter] = correct_text if letter == target else next(it)

        q["original_options"] = q["options"]
        q["original_correct_answer"] = old_correct
        q["options"] = new_options
        q["correct_answer"] = target

        if LETTER_IN_EXPLANATION.search(q.get("explanation", "")):
            flagged.append(q["question_id"])

    # Pinned questions keep their original order
    for q in questions:
        if is_pinned(q):
            q["original_correct_answer"] = q["correct_answer"]

    pinned_ids = [q["question_id"] for q in questions if is_pinned(q)]
    return pinned_ids, flagged


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python -m scripts.shuffle_options merged.json merged_shuffled.json")

    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    if dst.exists():
        sys.exit(f"{dst} already exists. Choose a new output name.")

    with open(src, encoding="utf-8") as f:
        data = json.load(f)

    pinned, flagged = shuffle_questions(data["questions"])

    with open(dst, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"Shuffled {len(data['questions']) - len(pinned)} questions -> {dst}")
    print(f"Left unshuffled (position-dependent options): {pinned}")
    print(f"Explanations that mention an option letter, fix by hand: {flagged}")