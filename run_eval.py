"""Run main.py on a set of questions and build a results table.

Usage:
  python run_eval.py        run all questions
  python run_eval.py 3      run only the first 3
Finished questions are skipped on rerun.
"""
import csv
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

QUESTIONS = [
    "How do RAG systems reduce hallucinations?",
    "What is the difference between LoRA and QLoRA?",
    "How does the transformer attention mechanism work?",
    "What causes overfitting and how can it be prevented?",
    "How do vector databases perform similarity search?",
    "What is the difference between bagging and boosting?",
    "How does gradient descent work?",
    "What is data drift in machine learning?",
    "How do convolutional neural networks detect features?",
    "What is reinforcement learning from human feedback?",
    "Why is ROC-AUC used for imbalanced classification?",
    "How does Docker differ from a virtual machine?",
    "What is the purpose of experiment tracking in MLOps?",
    "How do recommendation systems handle the cold start problem?",
    "What is tokenization in large language models?",
    "How does k-fold cross-validation work?",
    "What are the limitations of large language models?",
    "How does YOLO perform object detection?",
    "What is model quantization?",
    "How do multi-agent AI systems coordinate tasks?",
]

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
CSV_PATH = REPORTS / "eval_results.csv"
TABLE_PATH = REPORTS / "eval_table.md"
FIELDS = ["id", "question", "grounding", "claims", "seconds"]


def load_done():
    if not CSV_PATH.exists():
        return {}
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        return {row["question"]: row for row in csv.DictReader(f)}


def save(rows):
    rows = sorted(rows.values(), key=lambda r: int(r["id"]))
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    lines = ["| # | Question | Grounding (%) | Claims | Time (s) |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['id']} | {r['question']} | {r['grounding']} "
                     f"| {r['claims']} | {r['seconds']} |")
    avg_g = sum(float(r["grounding"]) for r in rows) / len(rows)
    avg_t = sum(float(r["seconds"]) for r in rows) / len(rows)
    lines.append(f"\n**Average over {len(rows)} questions:** "
                 f"grounding {avg_g:.1f}%, time {avg_t:.1f}s")
    TABLE_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else len(QUESTIONS)
    REPORTS.mkdir(exist_ok=True)
    rows = load_done()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}

    for i, question in enumerate(QUESTIONS[:limit], 1):
        if question in rows:
            print(f"[{i}] already done, skipping")
            continue
        print(f"[{i}/{limit}] {question}", flush=True)
        start = time.time()
        result = subprocess.run(
            [sys.executable, "main.py", question], cwd=ROOT, env=env,
            capture_output=True, text=True, encoding="utf-8", errors="replace")
        seconds = time.time() - start

        score = re.search(r"Grounding score:\s*([\d.]+)%", result.stdout)
        if result.returncode != 0 or not score:
            print("Stopped on this question. Error output:")
            print((result.stderr or result.stdout)[-1500:])
            print("Run the script again later to continue.")
            break

        claims = re.search(r"(\d+) claims checked", result.stdout)
        saved = re.search(r"Saved:\s*(.+)", result.stdout)
        if saved:
            report = ROOT / saved.group(1).strip()
            if report.exists():
                shutil.copy(report, REPORTS / f"q{i:02d}.md")

        rows[question] = {
            "id": i, "question": question, "grounding": score.group(1),
            "claims": claims.group(1) if claims else "",
            "seconds": f"{seconds:.1f}",
        }
        save(rows)
        print(f"    grounding {score.group(1)}%, {seconds:.0f}s", flush=True)

    if rows:
        print(f"Table saved to {TABLE_PATH}")


if __name__ == "__main__":
    main()
