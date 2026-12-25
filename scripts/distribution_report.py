#!/usr/bin/env python3
"""Distribution report for MCQ answer positions with chi-square test.

Prints:
1. Post-shuffle distribution (correct_answer) - counts, percentages, chi2 vs uniform
2. Pre-shuffle distribution (original_correct_answer) - counts, percentages, chi2 vs uniform
"""
import json
import sys
from pathlib import Path
from collections import Counter
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

try:
    from scipy.stats import chisquare
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("Warning: scipy not available, chi-square test will be skipped", file=sys.stderr)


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


def compute_distribution(questions, key="correct_answer"):
    """Compute count and percentage distribution for a given key."""
    positions = [q.get(key) for _, q in questions if q.get(key) in "ABCD"]
    counts = Counter(positions)
    total = len(positions)
    
    result = {}
    for letter in "ABCD":
        cnt = counts.get(letter, 0)
        pct = (cnt / total * 100) if total > 0 else 0.0
        result[letter] = {"count": cnt, "percent": pct}
    
    return result, total


def print_distribution_table(title, dist, total):
    """Print a formatted distribution table."""
    print(f"\n{title}")
    print(f"Total questions: {total}")
    print(f"{'Position':<10} {'Count':<8} {'Percentage':<12}")
    print("-" * 32)
    for letter in "ABCD":
        d = dist[letter]
        print(f"{letter:<10} {d['count']:<8} {d['percent']:.1f}%")
    print("-" * 32)


def chi_square_test(dist, total):
    """Perform chi-square goodness-of-fit test against uniform distribution."""
    if not SCIPY_AVAILABLE:
        return None, None
    
    if total == 0:
        return None, None
    
    observed = [dist[letter]["count"] for letter in "ABCD"]
    expected = [total / 4] * 4
    
    chi2, p = chisquare(observed, expected)
    return chi2, p


def main():
    if len(sys.argv) < 2:
        print("Usage: distribution_report.py <json_file_or_dir> [more_files_or_dirs...]")
        print("Example: distribution_report.py datacollection_output/Good\\ Data/")
        sys.exit(1)
    
    paths = sys.argv[1:]
    questions = load_json_files(paths)
    
    if not questions:
        print("No questions found in provided paths.")
        sys.exit(1)
    
    print(f"Loaded {len(questions)} questions from {len(paths)} path(s)")
    
    # Post-shuffle distribution (current correct_answer)
    post_dist, post_total = compute_distribution(questions, "correct_answer")
    print_distribution_table("POST-SHUFFLE Distribution (correct_answer)", post_dist, post_total)
    
    post_chi2, post_p = chi_square_test(post_dist, post_total)
    if post_chi2 is not None:
        print(f"Chi-square goodness-of-fit (vs uniform): χ²(3) = {post_chi2:.4f}, p = {post_p:.6f}")
    
    # Pre-shuffle distribution (original_correct_answer)
    # Only use questions that have original_correct_answer
    orig_questions = [(qid, q) for qid, q in questions if "original_correct_answer" in q]
    if orig_questions:
        pre_dist, pre_total = compute_distribution(orig_questions, "original_correct_answer")
        print_distribution_table("PRE-SHUFFLE Distribution (original_correct_answer)", pre_dist, pre_total)
        
        pre_chi2, pre_p = chi_square_test(pre_dist, pre_total)
        if pre_chi2 is not None:
            print(f"Chi-square goodness-of-fit (vs uniform): χ²(3) = {pre_chi2:.4f}, p = {pre_p:.6f}")
    else:
        print("\nPRE-SHUFFLE Distribution: No questions with original_correct_answer found")
        print("(These are likely older exports before the shuffle fix was applied)")
    
    # Summary for manuscript comparison
    print("\n" + "=" * 50)
    print("SUMMARY FOR MANUSCRIPT (Table 8 comparison)")
    print("=" * 50)
    print("Post-shuffle (should be ~uniform):")
    for letter in "ABCD":
        d = post_dist[letter]
        print(f"  {letter}: {d['count']} ({d['percent']:.1f}%)")
    if post_chi2 is not None:
        print(f"  χ²(3) = {post_chi2:.4f}, p = {post_p:.6f}")
    
    if orig_questions:
        print("\nPre-shuffle (original LLM bias):")
        for letter in "ABCD":
            d = pre_dist[letter]
            print(f"  {letter}: {d['count']} ({d['percent']:.1f}%)")
        if pre_chi2 is not None:
            print(f"  χ²(3) = {pre_chi2:.4f}, p = {pre_p:.6f}")


if __name__ == "__main__":
    main()
