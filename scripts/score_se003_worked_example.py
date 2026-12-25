#!/usr/bin/env python3
"""
Worked example: full LLM-augmented difficulty scoring for the first entry
in log.txt (SE_003), using the exact pipeline in
src/difficulty_estimation/llm_difficulty_estimator.py.

Primary normalization batch: the 50 softengineering questions in
Datasets/results/weighted/softengineering.json (SE_003 belongs to this batch).
The proxy statistics for SE_003 are taken from the fresh 5-question run in
proxy_probe_log.json.  A secondary 5-question probe batch is also reported
to show the effect of batch size on min-max normalization.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "difficulty_estimation"))
from feature_extraction import extract_features  # noqa: E402

WEIGHTS = {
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
    "Analyze": 4, "Evaluate": 5, "Create": 6,
}


def normalize(vals):
    mn, mx = min(vals), max(vals)
    if mx - mn == 0:
        return [0.5] * len(vals), mn, mx
    return [(v - mn) / (mx - mn) for v in vals], mn, mx


def label(score):
    return "Easy" if score < 0.33 else ("Medium" if score < 0.66 else "Hard")


def features_for(run):
    q = {
        "question": run["question"],
        "options": run["options"],
        "correct_answer": run["ground_truth_correct_answer"],
    }
    return extract_features(q)


def score_batch(runs, feats):
    """Replicates llm_difficulty_estimator.main() scoring over a batch."""
    n = len(runs)
    comp = [r["completion_time_s"] for r in runs]
    tok = [r["tokens"] for r in runs]
    corr = [1 if r["correct"] else 0 for r in runs]
    bloom_num = [BLOOM_MAP.get(r.get("bloom_level", "Unknown"), 3) for r in runs]

    norm_comp, c_mn, c_mx = normalize(comp)
    norm_tok, t_mn, t_mx = normalize(tok)
    _, corr_mn, corr_mx = normalize(corr)
    norm_inc = [1 - x for x in normalize(corr)[0]]
    norm_bloom, b_mn, b_mx = normalize(bloom_num)

    fnames = list(feats[0].keys())
    fvals = {name: [f[name] for f in feats] for name in fnames}
    norm_f = {name: normalize(v)[0] for name, v in fvals.items()}
    norm_f["bloom"] = norm_bloom

    raw = []
    for i in range(n):
        s = (WEIGHTS["completion_time"] * norm_comp[i]
             + WEIGHTS["tokens"] * norm_tok[i]
             + WEIGHTS["incorrect_penalty"] * norm_inc[i])
        for name, w in WEIGHTS.items():
            if name in norm_f:
                s += w * norm_f[name][i]
        raw.append(s)

    mn, mx = min(raw), max(raw)
    final = [(s - mn) / (mx - mn) if mx != mn else 0.5 for s in raw]

    return {
        "comp": comp, "tok": tok, "corr": corr, "bloom_num": bloom_num,
        "norm_comp": norm_comp, "norm_tok": norm_tok, "norm_inc": norm_inc,
        "norm_bloom": norm_bloom, "fvals": fvals, "norm_f": norm_f,
        "raw": raw, "final": final, "mn": mn, "mx": mx,
        "c_mn": c_mn, "c_mx": c_mx, "t_mn": t_mn, "t_mx": t_mx,
        "b_mn": b_mn, "b_mx": b_mx,
        "labels": [label(s) for s in final],
    }


def breakdown(batch, idx):
    rows = []
    for name, w in WEIGHTS.items():
        if name == "completion_time":
            val, nv = batch["comp"][idx], batch["norm_comp"][idx]
            mn, mx = batch["c_mn"], batch["c_mx"]
        elif name == "tokens":
            val, nv = batch["tok"][idx], batch["norm_tok"][idx]
            mn, mx = batch["t_mn"], batch["t_mx"]
        elif name == "incorrect_penalty":
            val, nv = batch["corr"][idx], batch["norm_inc"][idx]
            mn, mx = None, None
        elif name == "bloom":
            val, nv = batch["bloom_num"][idx], batch["norm_bloom"][idx]
            mn, mx = batch["b_mn"], batch["b_mx"]
        elif name in batch["norm_f"]:
            val, nv = batch["fvals"][name][idx], batch["norm_f"][name][idx]
            vals = batch["fvals"][name]
            mn, mx = min(vals), max(vals)
        else:
            continue
        rows.append({
            "feature": name, "weight": w, "raw": val, "min": mn, "max": mx,
            "norm": nv, "contribution": w * nv,
        })
    rows.sort(key=lambda r: -r["contribution"])
    return rows


def main():
    log = json.load(open(ROOT / "proxy_probe_log.json", encoding="utf-8"))
    probe = log["runs"]

    # ---- Primary: 50-item softengineering batch, SE_003 stats from fresh run
    se_data = json.load(open(
        ROOT / "Datasets" / "results" / "weighted" / "softengineering.json",
        encoding="utf-8",
    ))["detailed_results"]

    batch_runs = []
    for r in se_data:
        batch_runs.append({
            "question_id": None,
            "question": r["question"],
            "options": r["options"],
            "ground_truth_correct_answer": r["correct_answer"],
            "bloom_level": r.get("bloom_level"),
            "completion_time_s": r["completion_time"],
            "tokens": r["tokens"],
            "correct": r["correct"],
        })
    se_idx = next(i for i, r in enumerate(batch_runs)
                  if r["question"].startswith("According to the provided material, why is validation"))
    # substitute the fresh proxy statistics for SE_003
    batch_runs[se_idx]["completion_time_s"] = probe[0]["completion_time_s"]
    batch_runs[se_idx]["tokens"] = probe[0]["tokens"]
    batch_runs[se_idx]["correct"] = probe[0]["correct"]

    feats = [features_for(r) for r in batch_runs]
    batch = score_batch(batch_runs, feats)
    rows = breakdown(batch, se_idx)

    # ---- Secondary: 5-item probe batch
    probe_feats = [features_for(r) for r in probe]
    pbat = score_batch(probe, probe_feats)
    prows = breakdown(pbat, 0)

    # ---- Report
    print("=" * 78)
    print("LLM-AUGMENTED DIFFICULTY SCORING — WORKED EXAMPLE (SE_003)")
    print("=" * 78)
    print(f"Question : {probe[0]['question']}")
    for k, v in probe[0]["options"].items():
        print(f"  {k}) {v}")
    print(f"Bloom    : {probe[0]['bloom_level']} -> {BLOOM_MAP[probe[0]['bloom_level']]}")
    print(f"Proxy    : completion_time={probe[0]['completion_time_s']:.6f}s, "
          f"tokens={probe[0]['tokens']}, predicted={probe[0]['predicted']}, "
          f"correct={probe[0]['correct']}")

    print("\n--- Step 1: weighted-feature contributions (50-item batch normalization) ---")
    print(f"{'feature':<30}{'weight':>7}{'raw':>11}{'min':>10}{'max':>10}{'norm':>9}{'contrib':>11}")
    for r in rows:
        mn = "" if r["min"] is None else f"{r['min']:.4f}"
        mx = "" if r["max"] is None else f"{r['max']:.4f}"
        print(f"{r['feature']:<30}{r['weight']:>7.2f}{r['raw']:>11.4f}{mn:>10}{mx:>10}"
              f"{r['norm']:>9.4f}{r['contribution']:>11.6f}")
    print(f"{'SUM':<30}{'':>7}{'':>11}{'':>10}{'':>10}{'':>9}{batch['raw'][se_idx]:>11.6f}")

    print("\n--- Step 2: batch min-max of raw scores ---")
    print(f"raw_min={batch['mn']:.6f}  raw_max={batch['mx']:.6f}")
    print(f"final = (raw - raw_min)/(raw_max - raw_min) = {batch['final'][se_idx]:.6f}")
    print(f"bucket: <0.33 Easy | <0.66 Medium | else Hard -> {batch['labels'][se_idx]}")

    print("\n--- Step 3: code-style justification ---")
    top3 = [f"{r['feature']}={r['contribution']:.2f}" for r in rows[:3]]
    print(f"Empirical: {batch['labels'][se_idx]}. Score: {batch['final'][se_idx]:.3f}. "
          f"Comp: {probe[0]['completion_time_s']:.2f}s, tokens: {probe[0]['tokens']}, "
          f"{'correct' if probe[0]['correct'] else 'incorrect'}, "
          f"Bloom: {probe[0]['bloom_level']}. Top: {', '.join(top3)}")

    print("\n--- Secondary: same pipeline over the 5-question probe batch ---")
    print(f"{'id':<10}{'raw':>9}{'final':>9}  label")
    for i, r in enumerate(probe):
        print(f"{r['question_id']:<10}{pbat['raw'][i]:>9.4f}{pbat['final'][i]:>9.4f}  {pbat['labels'][i]}")
    print(f"SE_003 (5-item batch): final={pbat['final'][0]:.4f} -> {pbat['labels'][0]}")


if __name__ == "__main__":
    main()
