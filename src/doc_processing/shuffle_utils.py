"""Shared option-order safety rules and balanced MCQ option shuffling.

Used by RAGPipeline, scripts/shuffle.py and the GUI exporter so that
position-dependent options ("All of the above", "A and B", ...) are pinned
consistently everywhere.
"""
import random
import re
from collections import defaultdict

ALL_LETTERS = "ABCD"

# Superset of the previously separate pipeline/exporter patterns:
# catches "all/none/both/neither of the above/these/following",
# "both A and B", "neither A nor B", "A and B", and full-line "A, B, C" lists.
POSITION_DEPENDENT = re.compile(
    r"\b(all|none|both|neither)\s+(of\s+)?(the\s+)?(above|these|following)\b"
    r"|\b(both|neither)\s+[A-D]\b"
    r"|\bboth\s+[A-D]\s+and\s+[A-D]\b"
    r"|\bneither\s+[A-D]\s+nor\s+[A-D]\b"
    r"|\b[A-D]\s+(?:and|or|&)\s+[A-D]\b"
    r"|^\s*[A-D](\s*(,|and|&)\s*[A-D])+\s*$",
    re.IGNORECASE,
)

# Explanations that cite an option letter will be wrong after shuffling.
LETTER_IN_EXPLANATION = re.compile(r"\b[Oo]ption [A-D]\b|\bchoice [A-D]\b")


def is_position_dependent(question_dict):
    """Return True if any option depends on its position/letter."""
    options = question_dict.get("options") or {}
    return any(
        POSITION_DEPENDENT.search(str(text)) for text in options.values()
    )


def is_position_dependent_options(options):
    """Return True if any option text depends on its position/letter."""
    return any(POSITION_DEPENDENT.search(str(text)) for text in options)


def validate_question_for_shuffle(question_dict):
    """Return an error string if the question cannot be shuffled safely."""
    options = question_dict.get("options")
    correct = question_dict.get("correct_answer")

    if not isinstance(options, dict):
        return "options missing or not a dict"

    n_options = len(options)
    if not 2 <= n_options <= len(ALL_LETTERS):
        return f"expected 2-{len(ALL_LETTERS)} options; got {n_options}"

    letters = ALL_LETTERS[:n_options]
    expected_keys = set(letters)
    actual_keys = set(options.keys())
    if actual_keys != expected_keys:
        return f"options keys must be {','.join(letters)}; got {sorted(actual_keys)}"

    for k in letters:
        if not options[k] or not str(options[k]).strip():
            return f"option {k} is empty"

    if correct not in tuple(letters):
        return f"correct_answer must be in {letters}; got {correct!r}"

    texts = [options[k] for k in letters]
    if len(set(texts)) != n_options:
        return "duplicate option texts detected"

    return None


def shuffle_questions(questions, seed=42):
    """Balanced (stratified) option shuffle for an exported question set.

    - Position-dependent questions are pinned and left untouched.
    - Movable questions get correct-answer target letters distributed as
      evenly as possible across their option letters (one quota per letter,
      shuffled into random order).
    - Distractor texts are shuffled into the remaining slots.
    - Pre-shuffle options/correct answer are preserved for auditing.

    Returns (pinned_ids, flagged_ids).
    """
    rng = random.Random(seed)

    pinned = []
    movable = []
    invalid = []

    for idx, q in enumerate(questions):
        label = q.get("question_id", idx)
        error = validate_question_for_shuffle(q)
        if error:
            q["shuffle_error"] = error
            import warnings
            warnings.warn(
                f"[Shuffle] Invalid question ({error}): "
                f"{q.get('question', '')[:50]}..."
            )
            invalid.append(label)
        elif is_position_dependent(q):
            pinned.append((label, q))
        else:
            movable.append((label, q))

    # Balanced target positions per option count: as even as possible, in random order.
    flagged = []
    groups = defaultdict(list)
    for label, q in movable:
        groups[len(q["options"])].append((label, q))

    for n_options, group in groups.items():
        letters = ALL_LETTERS[:n_options]
        targets = [letters[i % n_options] for i in range(len(group))]
        rng.shuffle(targets)

        for (label, q), target in zip(group, targets):
            old_correct = q["correct_answer"]
            correct_text = q["options"][old_correct]
            others = [q["options"][l] for l in letters if l != old_correct]
            rng.shuffle(others)

            new_options = {}
            it = iter(others)
            for letter in letters:
                new_options[letter] = (
                    correct_text if letter == target else next(it)
                )

            q["original_options"] = q["options"]
            q["original_correct_answer"] = old_correct
            q["options"] = new_options
            q["correct_answer"] = target

            if LETTER_IN_EXPLANATION.search(q.get("explanation", "")):
                q["explanation_letter_mismatch"] = True
                flagged.append(label)

    # Pinned questions keep their original order
    for _label, q in pinned:
        q["original_correct_answer"] = q["correct_answer"]

    pinned_ids = [label for label, _q in pinned] + invalid
    return pinned_ids, flagged
