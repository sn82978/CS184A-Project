# Detecting Abnormal Bone Marrow Cells with Computer Vision (Group 3)

GitHub Repository URL: https://github.com/sn82978/CS184A-Project

- `README.md` - this file, one line per file in project/.
- `project.ipynb` - demo notebook: loads the saved ViT, ResNet50+kNN and CNN models, predicts on one test image per class, and shows the ViT's full test-set results.
- `project.html` - HTML export of `project.ipynb` with all cell outputs.
- `data/samples/` - one test image per class (ABE, BLA, FGC, HAC, KSC, LYI, normal) used by the notebook.
- `data/samples.csv` - file name and true label of each sample image.
- `data/test_report.txt` - ViT per-class precision/recall/F1 on the full test set.
- `data/confusion_matrix.png` - ViT confusion matrix on the full test set.
- `data/output_loss.png` - ViT training loss, validation loss and validation macro F1 per epoch.
- `src/ViT/best_vit.pt` - weights of our fine-tuned ViT-Base/16 (best validation macro F1 epoch).
- `src/ResNetkNN/resnet50_features.onnx` - frozen ImageNet ResNet50 (feature extractor) used to embed query images (weights in `resnet50_features.onnx.data`).
- `src/ResNetkNN/embeddings.npy` - L2-normalised ResNet50 embeddings of all training images (the kNN "model").
- `src/ResNetkNN/paths.npy` - image path of each row of `embeddings.npy`; its folder name gives the class label.
- `src/CNN/best_cnn.pth` - weights of our CNN trained from scratch (best validation macro F1 epoch).
- `src/preprocessing.py` - drops ART/NIF/OTH, merges the 12 normal cell types into one class, and creates the 70/15/15 split.
- `src/get_embeddings.ipynb` - extracts the ResNet50 embeddings and fits/evaluates the kNN baseline.
- `src/train_cnn.ipynb` - defines, trains and evaluates the CNN.
- `src/cnn_model.py` - the CNN architecture, importable by the demo notebook.
- `src/train_vit.py` - fine-tunes the pretrained ViT-Base, keeps the best epoch by validation macro F1, and evaluates once on the test set.
- `src/train_vit_sweep.py` - `train_vit.py` with hyperparameters taken from environment variables, used for the learning-rate sweep.
- `src/run_vit_sweep.sh` - shell script that runs the learning-rate sweep on the GPU server.
- `src/models_io.py` - helper functions that load the ViT, ResNet50+kNN and CNN models and make predictions (used by the notebook).
- `src/make_samples.py` - copies one random test image per class into `data/samples/` and writes `data/samples.csv`.

Requirements: python 3, numpy, pandas, matplotlib, pillow, torch, transformers, opencv-python, jupyter (optional: onnxruntime, used if OpenCV cannot load the ONNX model).