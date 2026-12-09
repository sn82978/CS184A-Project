"""
Copies ONE random test image per class into data/samples/ and writes data/samples.csv.

Run one time from project/:   python3 src/make_samples.py
"""
import os, shutil
import pandas as pd

ROOT = os.environ.get("DATA_ROOT", "/Volumes/Crucial X9/CS184A/CS184A-Project")   # folder that CONTAINS DATA_PP/
CLASSES = ["ABE", "BLA", "FGC", "HAC", "KSC", "LYI", "normal"]

test = pd.read_csv(os.path.join(ROOT, "DATA_PP", "test.csv"))
os.makedirs("data/samples", exist_ok=True)
rows = []
for c in CLASSES:
    src = os.path.join(ROOT, test[test.label == c].sample(1, random_state=42).iloc[0].filepath)
    dst = f"samples/{c}{os.path.splitext(src)[1].lower()}"
    shutil.copy2(src, os.path.join("data", dst))
    rows.append({"file": dst, "label": c})
pd.DataFrame(rows).to_csv("data/samples.csv", index=False)
print(pd.DataFrame(rows))