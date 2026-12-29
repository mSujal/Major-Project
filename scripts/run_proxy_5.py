"""
Run the weaker proxy model (openai/gpt-oss-20b) on 5 random questions
from merged.json and log the full verbatim reasoning output.

Uses the exact prompt and settings from the documented weaker-model procedure:
- model: openai/gpt-oss-20b
- temperature: 0.0
- max_tokens: 1000
- system: "You are a diligent student taking a multiple-choice test. Reason aloud step-by-step before giving your final answer. Do not skip reasoning steps."
"""
import json
import os
import random
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
JSONS_DIR = DATA_DIR / "Jsons"
RESULTS_DIR = DATA_DIR / "results"
load_dotenv(PROJECT_ROOT / ".env")
api_key = os.getenv("GROQ_API_KEY")

MODEL = "openai/gpt-oss-20b"
SEED = 42
N = 5

SYSTEM = (
    "You are a diligent student taking a multiple-choice test. "
    "Reason aloud step-by-step before giving your final answer. "
    "Do not skip reasoning steps."
)


def build_user_prompt(q):
    opts = "\n".join(f"{k}) {v}" for k, v in q["options"].items())
    return f"""Question: {q["question"]}
{opts}

Follow these steps:
1. Restate the question.
2. Analyze each option (A-D) explain why correct or incorrect.
3. Eliminate incorrect options.
4. Choose the best answer and explain.
5. On the last line, output your FINAL ANSWER as a single letter.

Begin:
"""


def main():
    if not api_key:
        raise ValueError("GROQ_API_KEY not set")
    # Load merged.json
    with open(JSONS_DIR / "merged.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    questions = data["questions"]
    print(f"Total questions in merged.json: {len(questions)}")

    # Pick 5 random questions (seeded for reproducibility)
    rng = random.Random(SEED)
    picked = rng.sample(questions, N)

    print(f"\nRandomly selected {N} questions (seed={SEED}):")
    for q in picked:
        print(f"  - {q['question_id']} [{q.get('subject')}] {q['question'][:70]}...")

    client = Groq(api_key=api_key)
    log = {
        "model": MODEL,
        "temperature": 0.0,
        "max_tokens": 1000,
        "seed": SEED,
        "system_prompt": SYSTEM,
        "source_file": "merged.json",
        "n_questions": N,
        "runs": [],
    }

    for i, q in enumerate(picked, 1):
        print(f"\n{'='*80}")
        print(f"[{i}/{N}] {q['question_id']} — {q['question'][:70]}...")
        print(f"{'='*80}")

        prompt = build_user_prompt(q)
        start = time.perf_counter()
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=1000,
        )
        end = time.perf_counter()

        raw = resp.choices[0].message.content
        matches = re.findall(r"\b([A-D])\b", raw)
        pred = matches[-1] if matches else "X"
        correct = pred == q["correct_answer"]

        print(raw)
        print(f"\n--- SUMMARY ---")
        print(f"Predicted: {pred} | Ground truth: {q['correct_answer']} | Correct: {correct}")
        print(
            f"Latency: {end - start:.2f}s | Completion time: "
            f"{resp.usage.completion_time:.2f}s | Tokens: {resp.usage.completion_tokens}"
        )

        log["runs"].append(
            {
                "question_id": q["question_id"],
                "subject": q.get("subject"),
                "question": q["question"],
                "options": q["options"],
                "ground_truth_correct_answer": q["correct_answer"],
                "bloom_level": q.get("bloom_level"),
                "prompt": prompt,
                "raw_verbatim_response": raw,
                "predicted": pred,
                "correct": correct,
                "latency_s": round(end - start, 5),
                "completion_time_s": resp.usage.completion_time,
                "tokens": resp.usage.completion_tokens,
            }
        )

    out_path = JSONS_DIR / "proxy_probe_log.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)
    print(f"\nFull verbatim log written to: {out_path}")

    # Question + options, then raw dump of whatever the model said
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_txt = RESULTS_DIR / "log.txt"
    blocks = []
    for r in log["runs"]:
        opts = "\n".join(f"{k}) {v}" for k, v in r["options"].items())
        blocks.append(
            f"Question: {r['question']}\n{opts}\n\n{r['raw_verbatim_response']}"
        )
    log_txt.write_text(
        "\n\n" + ("\n\n" + "=" * 60 + "\n\n").join(blocks) + "\n",
        encoding="utf-8",
    )
    print(f"Raw verbatim dump written to: {log_txt}")


if __name__ == "__main__":
    main()
