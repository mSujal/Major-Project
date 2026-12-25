#!/usr/bin/env python3
"""
Sensitivity analysis for the empirical difficulty estimator.

Tests how difficulty classifications (Easy/Medium/Hard) change when
feature weights are perturbed. Weights are labeled as heuristic.
"""
import json
import sys
import numpy as np
from pathlib import Path
from collections import Counter
import warnings
warnings.filterwarnings("ignore")

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "difficulty_estimation"))

from src.difficulty_estimation.llm_difficulty_estimator import (
    load_questions_from_files, solve_with_reasoning, normalize, MODEL
)
from feature_extraction import extract_features
from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
api_key = os.getenv("GROQ_API_KEY")

# Base weights from the estimator (heuristic)
BASE_WEIGHTS = {
    "completion_time": 0.10,
    "tokens": 0.05,
    "incorrect_penalty": 0.05,
    "bloom": 0.30,
    "gunning_fog": 0.03,
    "flesch_kincaid_grade": 0.02,
    "stem_word_count": 0.02,
    "avg_distractor_overlap": 0.10,
    "max_distractor_similarity": 0.10,
    "avg_distractor_similarity": 0.05,
    "negation_presence": 0.04,
    "clause_count": 0.03,
    "parse_tree_depth": 0.03,
    "quantitative_flag": 0.03,
    "content_word_density": 0.02,
    "distractor_count": 0.02,
    "distractor_length_variance": 0.02,
    "modal_presence": 0.02,
    "noun_ratio": 0.01,
    "verb_ratio": 0.01,
    "adj_ratio": 0.01,
    "stem_sentence_count": 0.01,
    "avg_word_length": 0.01,
}

BLOOM_MAP = {
    "Remember": 1, "Understand": 2, "Apply": 3,
    "Analyze": 4, "Evaluate": 5, "Create": 6
}

def classify(score):
    """Map normalized score to difficulty bucket."""
    if score < 0.33:
        return "Easy"
    elif score < 0.66:
        return "Medium"
    return "Hard"

def compute_difficulty(questions, results, feature_list, weights):
    """Compute difficulty labels given weights."""
    # Normalize empirical features
    comp_times = [r["completion_time"] for _, _, r in results]
    tokens = [r["tokens"] for _, _, r in results]
    corrects = [1 if r["correct"] else 0 for _, _, r in results]
    
    norm_comp = normalize(comp_times)
    norm_tok = normalize(tokens)
    norm_inc = [1 - c for c in normalize(corrects)]
    
    # Normalize extracted features
    f_names = list(feature_list[0].keys())
    f_vals = {name: [f[name] for f in feature_list] for name in f_names}
    norm_f = {name: normalize(vals) for name, vals in f_vals.items()}
    
    # Bloom
    bloom_numeric = [BLOOM_MAP.get(q.get("bloom_level", "Unknown"), 3) for q in questions]
    norm_f["bloom"] = normalize(bloom_numeric)
    
    # Compute scores
    raw_scores = []
    for i in range(len(results)):
        score = 0.0
        score += weights.get("completion_time", 0) * norm_comp[i]
        score += weights.get("tokens", 0) * norm_tok[i]
        score += weights.get("incorrect_penalty", 0) * norm_inc[i]
        for name, w in weights.items():
            if name in norm_f:
                score += w * norm_f[name][i]
        raw_scores.append(score)
    
    mn, mx = min(raw_scores), max(raw_scores)
    if mx != mn:
        final_scores = [(s - mn) / (mx - mn) for s in raw_scores]
    else:
        final_scores = [0.5] * len(raw_scores)
    
    return [classify(s) for s in final_scores], final_scores

def agreement_stats(labels1, labels2):
    """Compute Cohen's kappa and accuracy between two label sets."""
    try:
        from sklearn.metrics import cohen_kappa_score, accuracy_score
        kappa = cohen_kappa_score(labels1, labels2)
        acc = accuracy_score(labels1, labels2)
    except:
        # Fallback if sklearn not available
        agree = sum(1 for a, b in zip(labels1, labels2) if a == b)
        total = len(labels1)
        acc = agree / total
        # Simple kappa approximation
        p_o = acc
        # Expected agreement by chance
        from collections import Counter
        c1, c2 = Counter(labels1), Counter(labels2)
        p_e = sum((c1[k]/total) * (c2[k]/total) for k in set(c1) | set(c2))
        kappa = (p_o - p_e) / (1 - p_e) if p_e < 1 else 1.0
    return kappa, acc

def run_sensitivity_analysis(questions, results, feature_list, base_labels):
    """Run multiple sensitivity tests."""
    print("=" * 70)
    print("SENSITIVITY ANALYSIS FOR HEURISTIC WEIGHTS")
    print("=" * 70)
    print(f"Base distribution: {Counter(base_labels)}")
    print()
    
    # Test 1: One-at-a-time (OAT) weight perturbation ±50%
    print("TEST 1: One-at-a-time weight perturbation (±50%)")
    print("-" * 50)
    oat_results = {}
    for name, base_w in BASE_WEIGHTS.items():
        if base_w == 0:
            continue
        for factor in [0.5, 1.5]:
            test_weights = BASE_WEIGHTS.copy()
            test_weights[name] = base_w * factor
            labels, _ = compute_difficulty(questions, results, feature_list, test_weights)
            kappa, acc = agreement_stats(base_labels, labels)
            changed = sum(1 for a, b in zip(base_labels, labels) if a != b)
            key = f"{name} ×{factor}"
            oat_results[key] = {"kappa": kappa, "acc": acc, "changed": changed}
            if changed > 0:
                print(f"  {key:45s} → {changed:3d} questions changed (κ={kappa:.3f}, acc={acc:.3f})")
    
    # Summary of most sensitive weights
    print("\n  Most sensitive weights (most reclassifications):")
    sorted_oat = sorted(oat_results.items(), key=lambda x: x[1]["changed"], reverse=True)[:10]
    for key, vals in sorted_oat:
        print(f"    {key:45s} → {vals['changed']:3d} changed")
    
    # Test 2: Bloom weight sweep (it's the largest at 0.30)
    print("\nTEST 2: Bloom weight sweep (0.0 to 0.60)")
    print("-" * 50)
    bloom_results = []
    for bloom_w in np.linspace(0.0, 0.60, 13):
        test_weights = BASE_WEIGHTS.copy()
        test_weights["bloom"] = bloom_w
        labels, _ = compute_difficulty(questions, results, feature_list, test_weights)
        kappa, acc = agreement_stats(base_labels, labels)
        changed = sum(1 for a, b in zip(base_labels, labels) if a != b)
        bloom_results.append((bloom_w, changed, kappa, acc))
        print(f"  bloom={bloom_w:.2f} → {changed:3d} changed (κ={kappa:.3f})")
    
    # Test 3: Completion time + tokens (empirical features) sweep
    print("\nTEST 3: Empirical feature weights sweep (completion_time + tokens)")
    print("-" * 50)
    for ct_w in [0.0, 0.05, 0.10, 0.15, 0.20]:
        for tok_w in [0.0, 0.025, 0.05, 0.075, 0.10]:
            test_weights = BASE_WEIGHTS.copy()
            test_weights["completion_time"] = ct_w
            test_weights["tokens"] = tok_w
            labels, _ = compute_difficulty(questions, results, feature_list, test_weights)
            kappa, acc = agreement_stats(base_labels, labels)
            changed = sum(1 for a, b in zip(base_labels, labels) if a != b)
            if changed > 5:  # Only show notable changes
                print(f"  ct={ct_w:.3f}, tok={tok_w:.3f} → {changed:3d} changed (κ={kappa:.3f})")
    
    # Test 4: Random weight perturbation (Monte Carlo)
    print("\nTEST 4: Monte Carlo random perturbation (±30% on all weights, 100 trials)")
    print("-" * 50)
    np.random.seed(42)
    mc_changed = []
    mc_kappas = []
    for trial in range(100):
        test_weights = {}
        for name, w in BASE_WEIGHTS.items():
            # Log-normal perturbation to keep weights positive
            test_weights[name] = w * np.random.lognormal(0, 0.3)
        # Renormalize to sum to 1 (roughly)
        total = sum(test_weights.values())
        test_weights = {k: v/total for k, v in test_weights.items()}
        
        labels, _ = compute_difficulty(questions, results, feature_list, test_weights)
        kappa, _ = agreement_stats(base_labels, labels)
        changed = sum(1 for a, b in zip(base_labels, labels) if a != b)
        mc_changed.append(changed)
        mc_kappas.append(kappa)
    
    print(f"  Mean questions changed: {np.mean(mc_changed):.1f} ± {np.std(mc_changed):.1f}")
    print(f"  Mean Cohen's κ: {np.mean(mc_kappas):.3f} ± {np.std(mc_kappas):.3f}")
    print(f"  Max questions changed: {np.max(mc_changed)}")
    print(f"  Min Cohen's κ: {np.min(mc_kappas):.3f}")
    
    # Test 5: Boundary sensitivity (0.33 / 0.66 thresholds)
    print("\nTEST 5: Bucket boundary sensitivity")
    print("-" * 50)
    # Recompute base scores once
    comp_times = [r["completion_time"] for _, _, r in results]
    tokens = [r["tokens"] for _, _, r in results]
    corrects = [1 if r["correct"] else 0 for _, _, r in results]
    norm_comp = normalize(comp_times)
    norm_tok = normalize(tokens)
    norm_inc = [1 - c for c in normalize(corrects)]
    f_names = list(feature_list[0].keys())
    f_vals = {name: [f[name] for f in feature_list] for name in f_names}
    norm_f = {name: normalize(vals) for name, vals in f_vals.items()}
    bloom_numeric = [BLOOM_MAP.get(q.get("bloom_level", "Unknown"), 3) for q in questions]
    norm_f["bloom"] = normalize(bloom_numeric)
    
    raw_scores = []
    for i in range(len(results)):
        score = 0.0
        score += BASE_WEIGHTS.get("completion_time", 0) * norm_comp[i]
        score += BASE_WEIGHTS.get("tokens", 0) * norm_tok[i]
        score += BASE_WEIGHTS.get("incorrect_penalty", 0) * norm_inc[i]
        for name, w in BASE_WEIGHTS.items():
            if name in norm_f:
                score += w * norm_f[name][i]
        raw_scores.append(score)
    
    mn, mx = min(raw_scores), max(raw_scores)
    final_scores = [(s - mn) / (mx - mn) if mx != mn else 0.5 for s in raw_scores]
    
    # Check how many questions are near boundaries
    for threshold in [0.33, 0.66]:
        for margin in [0.01, 0.02, 0.05]:
            near = sum(1 for s in final_scores if abs(s - threshold) < margin)
            print(f"  Within ±{margin:.2f} of {threshold:.2f}: {near} questions")
    
    return {
        "oat": oat_results,
        "bloom_sweep": bloom_results,
        "monte_carlo": {"mean_changed": np.mean(mc_changed), "std_changed": np.std(mc_changed),
                        "mean_kappa": np.mean(mc_kappas), "std_kappa": np.std(mc_kappas)}
    }

def load_detailed_results(file_paths):
    """Load questions and results from detailed_results format."""
    all_questions = []
    all_results = []
    
    for fp in file_paths:
        with open(fp, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if isinstance(data, dict) and "detailed_results" in data:
            for item in data["detailed_results"]:
                # Create question dict
                q = {
                    "question": item["question"],
                    "options": item["options"],
                    "correct_answer": item["correct_answer"],
                    "bloom_level": item.get("bloom_level", "Unknown"),
                }
                all_questions.append(q)
                
                # Create mock result object that supports both attribute and dict access
                class MockResult(dict):
                    def __init__(self, d):
                        super().__init__(d)
                        self.__dict__.update(d)
                    def __getitem__(self, key):
                        return self.__dict__.get(key, super().get(key))
                r = MockResult(item)
                all_results.append((0, q, r))
    
    return all_questions, all_results

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Sensitivity analysis for difficulty estimator")
    parser.add_argument("--files", nargs="+", required=True, help="JSON files with detailed_results")
    parser.add_argument("--skip-llm", action="store_true", help="Skip LLM calls (always used with --files)")
    args = parser.parse_args()
    
    # Load questions and results from detailed_results format
    questions, all_results = load_detailed_results(args.files)
    if not questions:
        print("No questions loaded.")
        return
    print(f"Loaded {len(questions)} questions with cached results.")
    
    # Extract features
    print("Extracting features...")
    feature_list = [extract_features(q) for q in questions]
    
    # Base classification
    base_labels, base_scores = compute_difficulty(questions, all_results, feature_list, BASE_WEIGHTS)
    print(f"\nBase classification: {Counter(base_labels)}")
    
    # Run sensitivity analysis
    run_sensitivity_analysis(questions, all_results, feature_list, base_labels)

if __name__ == "__main__":
    main()