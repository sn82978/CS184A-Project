"""Loading and prediction helpers for the two saved models (used by project.ipynb and make_samples.py).

CNN:          3-block CNN trained from scratch (src/cnn_model.py), weights in Models/CNN/best_cnn.pth
ViT:          fine-tuned google/vit-base-patch16-224-in21k, weights in Models/ViT/best_vit.pt
ResNet50+kNN: frozen ImageNet ResNet50 (Models/ResNetkNN/resnet50_features.onnx) + the saved training embeddings
              (embeddings.npy, rows listed in paths.npy). 1-nearest-neighbour with cosine distance, as in the report.
"""
import os
import numpy as np
import torch
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

CLASSES = ["ABE", "BLA", "FGC", "HAC", "KSC", "LYI", "normal"]


# ---------------- CNN ----------------
def load_cnn(models_dir):
    from cnn_model import BoneMarrowCNN
    model = BoneMarrowCNN(num_classes=len(CLASSES))
    model.load_state_dict(torch.load(os.path.join(models_dir, "CNN", "best_cnn.pth"), map_location="cpu", weights_only=True))
    return model.eval()


def cnn_predict(model, paths):
    """Softmax probabilities (N, 7). Preprocessing = train_cnn.ipynb: resize to 224x224, scale to [0, 1] (no mean/std normalisation)."""
    xs = []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR)
        xs.append(torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1))
    with torch.no_grad():
        return torch.softmax(model(torch.stack(xs)), 1).numpy()


# ---------------- ViT ----------------
def load_vit(models_dir):
    from transformers import ViTConfig, ViTForImageClassification
    model = ViTForImageClassification(ViTConfig(num_labels=len(CLASSES)))  # same architecture as ViT-Base/16 + 7-way head
    model.load_state_dict(torch.load(os.path.join(models_dir, "ViT", "best_vit.pt"), map_location="cpu"))
    return model.eval()


def vit_predict(model, paths):
    """Returns softmax probabilities (N, 7). Preprocessing = train_vit.py eval_transform: resize 224, normalise to [-1, 1]."""
    xs = []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR)
        xs.append(torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1))
    x = (torch.stack(xs) - 0.5) / 0.5
    with torch.no_grad():
        return torch.softmax(model(pixel_values=x).logits.float(), 1).numpy()


# ---------------- ResNet50 + kNN ----------------
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _load_onnx(path):
    """OpenCV's ONNX importer is picky (some versions fail on weights stored in the external .onnx.data file),
    so fall back to onnxruntime (pip install onnxruntime) if OpenCV cannot load the network."""
    try:
        import cv2
        return {"backend": "opencv", "net": cv2.dnn.readNetFromONNX(path)}
    except Exception as e:
        print("OpenCV could not load the ONNX model; using onnxruntime instead. (", str(e).strip().splitlines()[0][:100], ")")
        import onnxruntime as ort
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        return {"backend": "onnxruntime", "net": sess, "input": sess.get_inputs()[0].name}


def load_knn(models_dir):
    d = os.path.join(models_dir, "ResNetkNN")
    knn = _load_onnx(os.path.join(d, "resnet50_features.onnx"))
    X = np.load(os.path.join(d, "embeddings.npy"), mmap_mode="r")        # already L2-normalised
    paths = np.load(os.path.join(d, "paths.npy"))
    # the class of each training image is the name of the folder it was stored in (DATA_PP/<class>/img.jpg)
    labels = np.array([os.path.basename(os.path.dirname(str(p).replace("\\", "/"))) for p in paths])
    assert len(labels) == len(X), (len(labels), len(X))
    knn.update({"X": X, "labels": labels})
    return knn


def knn_embed(knn, path):
    import cv2                                                             # preprocessing identical to get_embeddings.ipynb
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
    blob = cv2.dnn.blobFromImage((img.astype(np.float32) / 255.0 - _MEAN) / _STD)   # (1, 3, 224, 224) float32
    if knn["backend"] == "opencv":
        knn["net"].setInput(blob)
        v = knn["net"].forward()
    else:
        v = knn["net"].run(None, {knn["input"]: blob})[0]
    v = np.asarray(v).flatten().astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-12)


def knn_predict(knn, paths):
    """1-NN by cosine similarity (embeddings are unit length, so cosine similarity = dot product).
    Returns (predicted labels, similarity to the nearest training image, index of that training image)."""
    Q = np.stack([knn_embed(knn, p) for p in paths])
    sims = np.asarray(knn["X"] @ Q.T)
    idx = sims.argmax(0)
    return knn["labels"][idx], sims[idx, np.arange(len(paths))], idx