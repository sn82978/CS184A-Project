"""
Based on the best ViT model, get the confusion matrix & test report.
"""

import os
import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import ViTConfig, ViTForImageClassification
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm import tqdm


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

ViT_LOC = "/Volumes/Crucial X9/CS184A/CS184A-Project/project/src/ViT/best_vit.pt"
DATA_PP_LOC = "/Volumes/Crucial X9/CS184A/CS184A-Project/DATA_PP"

OUT_DIR = os.path.join(os.path.dirname(ViT_LOC), "test_results")
os.makedirs(OUT_DIR, exist_ok=True)

BATCH_SIZE = 32
NUM_CLASSES = 7

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

print(f"Using device: {device}", flush=True)


# ----------------------------------------------------------------------------
# Load dataset and class mapping
# ----------------------------------------------------------------------------

train_df = pd.read_csv(os.path.join(DATA_PP_LOC, "train.csv"))
test_df = pd.read_csv(os.path.join(DATA_PP_LOC, "test.csv"))

classes = sorted(train_df["label"].unique())
class_to_idx = {c: i for i, c in enumerate(classes)}

assert len(classes) == NUM_CLASSES

print(f"Classes: {classes}")
print(f"Class mapping: {class_to_idx}")
print(f"Test samples: {len(test_df)}")


# ----------------------------------------------------------------------------
# Test dataset
# ----------------------------------------------------------------------------

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5, 0.5, 0.5],
        std=[0.5, 0.5, 0.5]
    )
])


class BloodCellDataset(Dataset):

    def __init__(self, df, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # CSV paths are relative to the project root:
        # DATA_PP/normal/NGS_01185.jpg
        filepath = os.path.join(
            os.path.dirname(DATA_PP_LOC),
            row["filepath"]
        )

        with Image.open(filepath) as img:
            image = img.convert("RGB")

        image = self.transform(image)
        label = class_to_idx[row["label"]]

        return image, label


test_dataset = BloodCellDataset(test_df, test_transform)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ----------------------------------------------------------------------------
# Class-weighted cross-entropy
# ----------------------------------------------------------------------------

class_counts = train_df["label"].value_counts()

class_weights = torch.tensor([
    len(train_df) / (NUM_CLASSES * class_counts[c])
    for c in classes
], dtype=torch.float32).to(device)

criterion = nn.CrossEntropyLoss(
    weight=class_weights,
    reduction="sum"
)


# ----------------------------------------------------------------------------
# Initialize ViT and load the best checkpoint
# ----------------------------------------------------------------------------

config = ViTConfig(
    image_size=224,
    patch_size=16,
    num_channels=3,
    hidden_size=768,
    num_hidden_layers=12,
    num_attention_heads=12,
    intermediate_size=3072,
    num_labels=NUM_CLASSES,
    id2label={i: c for i, c in enumerate(classes)},
    label2id=class_to_idx
)

model = ViTForImageClassification(config)

print("\nLoading best checkpoint...", flush=True)

model.load_state_dict(
    torch.load(ViT_LOC, map_location="cpu", weights_only=True)
)

model = model.to(device)
model.eval()


# ----------------------------------------------------------------------------
# Evaluation function
# ----------------------------------------------------------------------------

@torch.no_grad()
def evaluate(loader, desc="Test"):
    total_loss = 0.0
    total_weight = 0.0

    all_preds = []
    all_labels = []

    model.eval()

    for images, labels in tqdm(loader, desc=desc):

        images = images.to(device)
        labels = labels.to(device)

        logits = model(pixel_values=images).logits
        loss = criterion(logits, labels)

        preds = logits.argmax(dim=1)

        total_loss += loss.item()
        total_weight += class_weights[labels].sum().item()

        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    return total_loss / total_weight, all_preds, all_labels


# ----------------------------------------------------------------------------
# Final test evaluation with the best checkpoint
# ----------------------------------------------------------------------------

print("\nEvaluating best checkpoint on the test set...", flush=True)

test_loss, test_preds, test_labels = evaluate(
    test_loader, desc="Test"
)

test_f1 = f1_score(
    test_labels,
    test_preds,
    labels=list(range(NUM_CLASSES)),
    average="macro",
    zero_division=0
)

print(
    f"Test loss {test_loss:.4f}, test macro F1 {test_f1:.4f}",
    flush=True
)

names = [str(c) for c in classes]

report = classification_report(
    test_labels,
    test_preds,
    target_names=names,
    labels=list(range(NUM_CLASSES)),
    digits=4,
    zero_division=0
)

print(report)

with open(os.path.join(OUT_DIR, "test_report.txt"), "w") as f:
    f.write(
        f"test loss {test_loss:.4f}\n"
        f"test macro F1 {test_f1:.4f}\n\n"
        f"{report}"
    )


# ----------------------------------------------------------------------------
# Confusion matrix
# ----------------------------------------------------------------------------

cm = confusion_matrix(
    test_labels,
    test_preds,
    labels=list(range(NUM_CLASSES))
)

pd.DataFrame(
    cm, index=names, columns=names
).to_csv(
    os.path.join(OUT_DIR, "confusion_matrix.csv")
)

fig, ax = plt.subplots(figsize=(7, 6))

im = ax.imshow(cm, cmap="Blues")

ax.set_xticks(range(NUM_CLASSES))
ax.set_xticklabels(names, rotation=45, ha="right")
ax.set_yticks(range(NUM_CLASSES))
ax.set_yticklabels(names)

ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title("ViT Confusion Matrix")

for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        ax.text(
            j, i, cm[i, j],
            ha="center",
            va="center",
            color="white" if cm[i, j] > cm.max() / 2 else "black"
        )

fig.colorbar(im)
fig.tight_layout()

fig.savefig(
    os.path.join(OUT_DIR, "confusion_matrix.png"),
    dpi=300
)

plt.close(fig)

print(f"\nDone. Results are in {OUT_DIR}", flush=True)