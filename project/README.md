# Detecting Abnormal Bone Marrow Cells with Computer Vision (Group 3)

GitHub Repository URL: https://github.com/sn82978/CS184A-Project

## File Descriptions

### Project Files

- `README.md`: this file, describing the files in `project/`.
- `project.ipynb`: demo notebook: loads the saved ViT, ResNet50+kNN and CNN models, predicts on one test image per class, and shows the ViT's full test-set results.
- `project.html`: HTML export of `project.ipynb` with all cell outputs.

### Data and Results

- `data/samples/`: one test image per class (ABE, BLA, FGC, HAC, KSC, LYI, normal) used by the notebook.
- `data/samples.csv`: file name and true label of each sample image.
- `data/test_report.txt`: ViT per-class precision, recall, and F1-scores on the full test set.
- `data/output_loss.png`: ViT training loss, validation loss, and validation macro F1 per epoch.

### CNN

- `src/CNN/best_cnn.pth`: weights of our final CNN trained from scratch, selected by the highest validation macro F1-score.
- `src/CNN/best_cnn_baseline.pth`: saved weights of our baseline CNN.
- `src/CNN/train_cnn.ipynb`: defines, trains, tunes, and evaluates the CNN.

### ResNet50 + kNN

- `src/ResNetkNN/get_embeddings.ipynb`: extracts the ResNet50 embeddings and fits, tunes, and evaluates the kNN baseline.
- `src/ResNetkNN/resnet50_features.onnx`: frozen ImageNet-pretrained ResNet50 feature extractor used to embed query images.
- `src/ResNetkNN/resnet50_features.onnx.data`: external weights associated with the exported ONNX model.
- `src/ResNetkNN/embeddings.npy`: L2-normalized ResNet50 embeddings of all training images (the kNN "model").
- `src/ResNetkNN/paths.npy`: image path corresponding to each row of `embeddings.npy`; its folder name gives the class label.
- `src/ResNetkNN/val_embeddings.npy`: ResNet50 embeddings of the validation images used for hyperparameter tuning.
- `src/ResNetkNN/val_paths.npy`: image paths corresponding to the validation embeddings.

### Vision Transformer (ViT)

- `src/ViT/best_vit.pt`: weights of our fine-tuned ViT-Base/16, selected by the highest validation macro F1-score across the learning rate sweep.
- `src/ViT/train_vit_sweep.py`: fine-tunes the pretrained ViT-Base using hyperparameters specified through environment variables and saves the best checkpoint based on validation macro F1.
- `src/ViT/run_vit_sweep.sh`: shell script that runs the learning rate sweep on the GPU server.
- `src/ViT/get_confusion_matrix.py`: loads the best ViT checkpoint, evaluates it on the full test set, and generates a classification report and confusion matrix without retraining.
- `src/ViT/vit_sweep_nohup.log`: combined training log for all five learning rate experiments, including per-epoch metrics and the final sweep summary.
- `src/ViT/test_results/test_report.txt`: final ViT test loss, accuracy, macro F1, and per-class precision, recall, and F1-scores.
- `src/ViT/test_results/confusion_matrix.csv`: numerical confusion matrix for the best ViT on the full test set.
- `src/ViT/test_results/vit_confusion.png`: visualization of the ViT test confusion matrix.

### ViT Hyperparameter Tuning Results

- `src/ViT/vit_sweep/lr_1e-5/`: results for learning rate 0.00001. The pt file is not included since it was too big.
- `src/ViT/vit_sweep/lr_2e-5/`: results for learning rate 0.00002. The pt file is not included since it was too big.
- `src/ViT/vit_sweep/lr_3e-5_BEST/`: results for learning rate 0.00003, which achieved the highest validation macro F1-score (0.6651). The pt file is not included since it was too big.
- `src/ViT/vit_sweep/lr_5e-5/`: results for learning rate 0.00005. The pt file is not included since it was too big.
- `src/ViT/vit_sweep/lr_1e-4/`: results for learning rate 0.0001. The pt file is not included since it was too big.

Each learning rate directory contains the following files:

- `best_vit.pt`: model checkpoint corresponding to the highest validation macro F1-score for that learning rate.
- `history.json`: training and validation metrics recorded across all epochs.
- `output_loss.png`: visualization of training loss, validation loss, and validation macro F1 across epochs.
- `summary.json`: summary of the experiment configuration and results.
- `train.log`: training log for the individual experiment.

### Supporting Scripts and Model Comparison

- `src/cnn_model.py`: the CNN architecture, importable by the demo notebook.
- `src/models_io.py`: helper functions that load the ViT, ResNet50+kNN, and CNN models and make predictions (used by the demo notebook).
- `src/make_samples.py`: copies one random test image per class into `data/samples/` and writes `data/samples.csv`.
- `src/data_view.ipynb`: notebook for exploring and visualizing the dataset.
- `src/get_hist.py`: extracts the test classification results for all three models and generates a grouped bar chart comparing per-class F1-scores and overall macro F1-scores.
- `src/model_comparison.csv`: per-class F1-scores and overall macro F1-scores for the best CNN, ResNet50+kNN, and ViT models on the test set.
- `src/model_comparison.png`: grouped bar chart comparing the test F1-scores of all three models.

## Requirements

Python 3, NumPy, pandas, Matplotlib, Pillow, PyTorch, torchvision, Hugging Face Transformers, OpenCV (`opencv-python`), scikit-learn, tqdm, PaCMAP, and Jupyter.
