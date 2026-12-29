"""Verify exported MCQ JSON files for correctness.

Checks:
1. Every question has 2-4 contiguous option keys starting at A (A-D)
2. correct_answer is one of the present option keys
3. Where original_options and original_correct_answer exist, the text at
   correct_answer equals the text at original_correct_answer in the original
"""  
import json
import sys
from pathlib import Path
from collections import Counter
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

LETTERS = "ABCD"  

def verify_question(q, q_id):
    """Verify a single question. Returns (is_valid, error_message)."""
    # # Check options exist and have A-D keys
    # options = q.get("options")
    # if not isinstance(options, dict):
    #     return False, f"options missing or not a dict"
    #
    # expected_keys = set("ABCD")
    # actual_keys = set(options.keys())
    # if actual_keys != expected_keys:
    #     return False, f"options keys must be A,B,C,D; got {sorted(actual_keys)}"
    #
    # # Check non-empty text for each option
    # for k in "ABCD":
    #     if not options[k] or not options[k].strip():
    #         return False, f"option {k} is empty"
    #
    # # Check correct_answer
    # correct = q.get("correct_answer")
    # if correct not in "ABCD":
    #     return False, f"correct_answer must be in ABCD; got {correct!r}"
    #
    # # Check consistency with original if available
    # if "original_options" in q and "original_correct_answer" in q:
    #     orig_options = q["original_options"]
    #     orig_correct = q["original_correct_answer"]
    #
    #     if orig_correct not in "ABCD":
    #         return False, f"original_correct_answer invalid: {orig_correct!r}"
    #
    #     if orig_correct not in orig_options:
    #         return False, f"original_correct_answer {orig_correct!r} not in original_options"
    #
    #     orig_correct_text = orig_options[orig_correct]
    #     new_correct_text = options[correct]
    #
    #     if orig_correct_text != new_correct_text:
    #         return False, (
    #             f"correct_answer text mismatch: "
    #             f"original[{orig_correct}]='{orig_correct_text}' != "
    #             f"shuffled[{correct}]='{new_correct_text}'"
    #         )
    #
    # return True, ""
    # Check options exist and have 2-4 contiguous keys from A.
    options = q.get("options")
    if not isinstance(options, dict):
        return False, "options missing or not a dict"
    num_options = len(options)
    if not 2 <= num_options <= len(LETTERS):
        return False, f"options keys must contain 2-4 choices; got {num_options}"
    expected_keys = set(LETTERS[:num_options])
    actual_keys = set(options.keys())
    if actual_keys != expected_keys:
        return False, (
            f"options keys must be contiguous from A ({','.join(LETTERS[:num_options])}); "
            f"got {sorted(actual_keys)}"
        )

    # Check non-empty text for each option
    for k in sorted(expected_keys):
        val = options[k]
        if not isinstance(val, str) or not val.strip():
            return False, f"option {k} is empty"

    # Check correct_answer without crashing on missing/non-string values
    correct = q.get("correct_answer")
    if not isinstance(correct, str) or correct not in expected_keys:
        return False, (
            f"correct_answer must be one of {','.join(LETTERS[:num_options])}; "
            f"got {correct!r}"
        )

    # Check consistency with original if available
    if "original_options" in q and "original_correct_answer" in q:
        orig_options = q["original_options"]
        orig_correct = q["original_correct_answer"]
        if not isinstance(orig_options, dict):
            return False, "original_options missing or not a dict"
        if not isinstance(orig_correct, str) or orig_correct not in set(LETTERS):
            return False, f"original_correct_answer invalid: {orig_correct!r}"
        if orig_correct not in orig_options:
            return False, f"original_correct_answer {orig_correct!r} not in original_options"
        orig_correct_text = orig_options[orig_correct]
        new_correct_text = options[correct]
        if orig_correct_text != new_correct_text:
            return False, (
                f"correct_answer text mismatch: "
                f"original[{orig_correct}]='{orig_correct_text}' != "
                f"shuffled[{correct}]='{new_correct_text}'"
            )

    return True, ""


def load_json_files(paths):
    """Load all JSON files from given paths (files or directories)."""
    all_questions = []
    for path in paths:
        p = Path(path)
        if p.is_file() and p.suffix == ".json":
            files = [p]
        elif p.is_dir():
            files = list(p.rglob("*.json"))
        else:
            print(f"Warning: {path} not found or not a JSON file/directory", file=sys.stderr)
            continue
        
        for f in files:
            try:
                with open(f, "r", encoding="utf-8") as fp:
                    data = json.load(fp)
                
                # Handle both direct question list and wrapped format
                if isinstance(data, dict) and "questions" in data:
                    questions = data["questions"]
                    topic = data.get("topic", f.stem)
                elif isinstance(data, list):
                    questions = data
                    topic = f.stem
                else:
                    print(f"Warning: Unexpected format in {f}", file=sys.stderr)
                    continue
                
                for i, q in enumerate(questions):
                    q_id = f"{topic}_q{i}"
                    all_questions.append((q_id, q))
                    
            except Exception as e:
                print(f"Error loading {f}: {e}", file=sys.stderr)
    
    return all_questions


def main():
    if len(sys.argv) < 2:
        print("Usage: verify_export.py <json_file_or_dir> [more_files_or_dirs...]")
        print("Example: verify_export.py datacollection_output/Good\\ Data/")
        sys.exit(1)
    
    paths = sys.argv[1:]
    questions = load_json_files(paths)
    
    if not questions:
        print("No questions found in provided paths.")
        sys.exit(1)
    
    print(f"Checking {len(questions)} questions...")
    
    failures = []
    for q_id, q in questions:
        valid, error = verify_question(q, q_id)
        if not valid:
            failures.append((q_id, error))
    
    print(f"\nResults:")
    print(f"  Total checked: {len(questions)}")
    print(f"  Passed: {len(questions) - len(failures)}")
    print(f"  Failed: {len(failures)}")
    
    if failures:
        print("\nFailures:")
        for q_id, error in failures:
            print(f"  {q_id}: {error}")
        sys.exit(1)
    else:
        print("\nAll questions passed verification!")
        sys.exit(0)


if __name__ == "__main__":
    main()
