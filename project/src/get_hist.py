"""
Generate a grouped bar chart of per-class F1-scores and
macro F1 across the best CNN, ResNet50 + kNN, and ViT
on the test set.
"""

import json
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent

CNN_LOC = ROOT / "CNN/train_cnn.ipynb"
KNN_LOC = ROOT / "ResNetkNN/get_embeddings.ipynb"
VIT_LOC = ROOT / "ViT/test_results/test_report.txt"

OUT_LOC = ROOT / "model_comparison.png"

CLASSES = ["ABE", "BLA", "FGC", "HAC", "KSC", "LYI", "normal"]

TEST_SIZE = 22187

# Set these to notebook cell indices if multiple test reports are found.
CNN_CELL = None
KNN_CELL = None


# ----------------------------------------------------------------------------
# Extract F1-scores from classification reports
# ----------------------------------------------------------------------------

def parse_report(report):
    scores = {}
    total_support = 0

    for label in CLASSES:
        pattern = (
            rf"^\s*{re.escape(label)}\s+"
            r"(\d+\.\d+)\s+"  # Precision
            r"(\d+\.\d+)\s+"  # Recall
            r"(\d+\.\d+)\s+"  # F1-score
            r"(\d+)\s*$"      # Support
        )

        match = re.search(pattern, report, re.MULTILINE)

        if match is None:
            return None

        scores[label] = float(match.group(3))
        total_support += int(match.group(4))

    # Ensure that these are test results, not validation results.
    if total_support != TEST_SIZE:
        return None

    macro_match = re.search(
        r"^\s*macro avg\s+"
        r"(\d+\.\d+)\s+"
        r"(\d+\.\d+)\s+"
        r"(\d+\.\d+)\s+"
        r"(\d+)\s*$",
        report,
        re.MULTILINE
    )

    scores["Macro F1"] = (
        float(macro_match.group(3))
        if macro_match
        else np.mean([scores[c] for c in CLASSES])
    )

    return scores


# ----------------------------------------------------------------------------
# Extract saved classification reports from Jupyter notebooks
# ----------------------------------------------------------------------------

def read_notebook(path, cell_index=None):
    with open(path, "r") as f:
        notebook = json.load(f)

    reports = []

    for i, cell in enumerate(notebook["cells"]):

        if cell_index is not None and i != cell_index:
            continue

        for output in cell.get("outputs", []):

            if "text" in output:
                text = output["text"]
            else:
                text = output.get("data", {}).get("text/plain", "")

            if isinstance(text, list):
                text = "".join(text)

            scores = parse_report(text)

            if scores is not None:
                reports.append((i, scores))

    if not reports:
        raise ValueError(
            f"No saved test classification report found in {path.name}."
        )

    if len(reports) > 1:
        print(f"\nMultiple test reports found in {path.name}:")

        for i, scores in reports:
            print(f"Cell {i}: Macro F1 = {scores['Macro F1']:.4f}")

        raise ValueError(
            "Specify the cell index of the best model's test report."
        )

    i, scores = reports[0]

    print(f"Loaded report from {path.name}, cell {i}")

    return scores


# ----------------------------------------------------------------------------
# Load model results
# ----------------------------------------------------------------------------

cnn_scores = read_notebook(CNN_LOC, CNN_CELL)
knn_scores = read_notebook(KNN_LOC, KNN_CELL)

with open(VIT_LOC, "r") as f:
    vit_scores = parse_report(f.read())

if vit_scores is None:
    raise ValueError("Could not parse ViT test report.")

labels = CLASSES + ["Macro F1"]

df = pd.DataFrame({
    "ResNet50 + kNN": knn_scores,
    "CNN": cnn_scores,
    "ViT": vit_scores
}).reindex(labels)

print("\nTest F1-score comparison:")
print(df.to_string(float_format=lambda x: f"{x:.4f}"))

df.to_csv(ROOT / "model_comparison.csv")


# ----------------------------------------------------------------------------
# Generate grouped bar chart
# ----------------------------------------------------------------------------

x = np.arange(len(labels), dtype=float)
width = 0.25

# Separate overall macro F1 from the individual classes.
x[-1] += 0.5

fig, ax = plt.subplots(figsize=(12, 5))

ax.bar(
    x - width,
    df["ResNet50 + kNN"],
    width,
    label="ResNet50 + kNN"
)

ax.bar(
    x,
    df["CNN"],
    width,
    label="CNN"
)

ax.bar(
    x + width,
    df["ViT"],
    width,
    label="ViT"
)

ax.set_xticks(x)
ax.set_xticklabels(labels)

ax.set_xlabel("Cell Class")
ax.set_ylabel("F1-score")
ax.set_title("Test F1-score Comparison Across Models")

ax.set_ylim(0, 1.05)
ax.set_yticks(np.arange(0, 1.1, 0.1))

ax.axvline(
    len(CLASSES) - 0.25,
    color="gray",
    linestyle="--",
    linewidth=1
)

ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.set_axisbelow(True)
ax.legend(loc="upper left")

fig.tight_layout()
fig.savefig(OUT_LOC, dpi=300, bbox_inches="tight")

print(f"\nFigure saved to {OUT_LOC}")

plt.show()