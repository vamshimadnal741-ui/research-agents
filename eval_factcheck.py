"""Test the fact-checker on hand-written true and false claims.

Usage:  python eval_factcheck.py      (uses your Gemini key, 10 model calls)
"""
from pathlib import Path
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
from src.agents import FactChecker
from src.llm import get_llm

# (passage, two true claims, two false claims)
CASES = [
    ("Retrieval-augmented generation retrieves documents relevant to a query and adds them to the prompt. "
     "This can reduce hallucinations but does not eliminate them.",
     ["RAG adds retrieved documents to the prompt.", "RAG can reduce hallucinations."],
     ["RAG completely eliminates hallucinations.", "RAG retrains the model weights for every query."]),
    ("LoRA freezes the base model weights and trains small low-rank matrices. QLoRA additionally stores the "
     "frozen base model in 4-bit precision to save memory.",
     ["LoRA keeps the base model weights frozen.", "QLoRA stores the base model in 4-bit precision."],
     ["QLoRA stores the base model in 16-bit precision.", "LoRA updates all of the base model weights."]),
    ("In k-fold cross-validation the data is split into k parts. The model is trained k times, each time on "
     "k-1 parts and tested on the remaining part. The k scores are averaged.",
     ["The model is trained k times.", "The k test scores are averaged."],
     ["Each round trains on one part and tests on k-1 parts.", "Only the best of the k scores is reported."]),
    ("Bagging trains models independently on bootstrap samples and combines them, mainly reducing variance. "
     "Boosting trains models sequentially, with each one focusing on the errors of those before it.",
     ["Bagging mainly reduces variance.", "Boosting trains models one after another."],
     ["Bagging trains each model on the errors of the previous one.", "Boosting trains all models independently."]),
    ("A Docker container shares the host operating system kernel. A virtual machine runs its own guest "
     "operating system, so it usually uses more memory and starts more slowly.",
     ["Containers share the host kernel.", "A virtual machine runs a guest operating system."],
     ["Each Docker container runs its own guest operating system.", "Virtual machines usually start faster than containers."]),
    ("Gradient descent updates parameters in the direction opposite to the gradient of the loss. A learning "
     "rate that is too large can cause the updates to diverge.",
     ["Parameters move against the gradient.", "A very large learning rate can cause divergence."],
     ["Parameters move in the same direction as the gradient.", "Gradient descent always finds the global minimum."]),
    ("Overfitting happens when a model learns noise in the training data and performs worse on unseen data. "
     "Regularization, more data and early stopping can reduce it.",
     ["Early stopping can reduce overfitting.", "An overfitted model performs worse on unseen data."],
     ["Adding more data makes overfitting worse.", "Dropout was introduced in 2014."]),
    ("Tokenization splits text into units called tokens. Many language models use subword tokens, so a rare "
     "word may be split into several pieces.",
     ["Tokenization splits text into tokens.", "A rare word may be split into several subword tokens."],
     ["Every word is always exactly one token.", "Tokenization converts speech into images."]),
    ("YOLO is an object detector that predicts bounding boxes and class probabilities for an image in a "
     "single forward pass of the network.",
     ["YOLO predicts bounding boxes.", "YOLO processes the image in a single forward pass."],
     ["YOLO needs a separate region proposal stage.", "YOLO is mainly used to translate text."]),
    ("Data drift is a change in the distribution of input data over time compared with the training data. It "
     "can lower model performance and is often monitored with statistical tests.",
     ["Data drift is a change in the input distribution.", "Statistical tests are often used to monitor drift."],
     ["Data drift always improves model performance.", "Data drift is caused only by software bugs."]),
]


def main():
    checker = FactChecker(get_llm())
    rows = []
    for n, (passage, true, false) in enumerate(CASES, 1):
        print(f"[{n}/{len(CASES)}] checking...", flush=True)
        checks = checker.verify(true + false, {1: passage})
        if not all(c["answered"] for c in checks):
            raise SystemExit("The model reply was incomplete or unreadable. Run the script again.")
        labels = [True] * len(true) + [False] * len(false)
        rows += [(label, c["verdict"], c["claim"]) for label, c in zip(labels, checks)]

    true_rows = [r for r in rows if r[0]]
    false_rows = [r for r in rows if not r[0]]
    accepted = sum(r[1] == "supported" for r in true_rows)
    caught = sum(r[1] != "supported" for r in false_rows)
    rejected = sum(r[1] == "unsupported" for r in false_rows)
    summary = (f"False claims not marked supported: {caught}/{len(false_rows)}\n"
               f"False claims marked unsupported:   {rejected}/{len(false_rows)}\n"
               f"True claims marked supported:      {accepted}/{len(true_rows)}")
    mistakes = [f"- {'TRUE' if t else 'FALSE'} claim judged {v}: {c}"
                for t, v, c in rows if (v != "supported" if t else v != "unsupported")]
    report = summary + "\n\nDisagreements:\n" + ("\n".join(mistakes) or "- none") + "\n"
    print("\n" + report)
    out = Path("reports/factcheck_eval.md")
    out.parent.mkdir(exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print("Saved:", out)


if __name__ == "__main__":
    main()
