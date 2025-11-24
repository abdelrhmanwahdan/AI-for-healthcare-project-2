# Hippocampus Segmentation Project – Section 2

## Project Overview

This project implements a full end-to-end deep learning pipeline to automatically segment the hippocampus from 3D MRI brain volumes. The hippocampus is a key biomarker for Alzheimer’s disease; accurate quantification of its volume over time can help clinicians assess disease progression.

- **Section 1**: Dataset curation, EDA, normalization, understanding the imaging metadata.
- **Section 2**: Training a 2D U-Net model to segment anterior/posterior hippocampal regions from MRI slices.
- **Section 3 (next)**: Integrating the trained model into a clinical-style PACS pipeline.

This README summarizes Section 2, including training details, metrics, artifacts, and instructions.

---

## Training Configuration

### Model & Pipeline

- **Architecture**: Recursive 2D U-Net
- **Framework**: PyTorch
- **Loss Function**: CrossEntropyLoss
- **Optimizer**: Adam (learning rate 0.0002)
- **Scheduler**: ReduceLROnPlateau
- **Batch Size**: 8
- **Patch Size**: 64 × 64 pixels
- **Epochs**: 10
- **Normalization**: All images scaled to the [0, 1] range
- **Labels**: Integer masks  
  - 0 = background  
  - 1 = anterior hippocampus  
  - 2 = posterior hippocampus  

### Data Split

A 70/15/15 split is used:

- **Train Set**: 70%
- **Validation Set**: 15%
- **Test Set**: 15%

---

## How to Run the Training Code

### 1. Ensure Your Dataset Is Ready
Place your curated dataset from Section 1 into:

```
section1/out/images  
section1/out/labels  
```

### 2. Run Training

Navigate to:

```
section2/src/
```

Run:

```bash
python run_ml_pipeline.py
```

This will:

- Train the U-Net
- Save TensorBoard logs in `runs/`
- Save final model checkpoint as `model.pth`
- Produce a `results.json` test report

### 3. View TensorBoard

Run:

```bash
tensorboard --logdir runs --bind_all
```

Open your browser at:

```
http://localhost:6006
```

You should see training & validation losses, sample predictions, and segmentation examples.

---

## Test Report

After training, results are saved in:

```
section2/out/results.json
```

Your expected performance:

- **Average Dice Score ≈ 0.90**
- **Average Jaccard Score ≈ 0.80**

Example report structure:

```json
{
  "mean_dice": 0.90,
  "mean_jaccard": 0.82,
  "dice_scores": [...],
  "jaccard_scores": [...]
}
```

If you implemented extra metrics (sensitivity, specificity), include them as well.

---

## TensorBoard Screenshots (Required for Submission)

Place the following into `section2/out/`:

- Training loss curve screenshot
- Validation loss curve screenshot
- Example model predictions screenshot (early training vs later)

These demonstrate model convergence and segmentation quality.

---

## Trained Model File

The trained model checkpoint is saved as:

```
section2/out/model.pth
```

This file is later used in Section 3 for inference inside the PACS pipeline.

---

## Additional (Optional but Recommended) Deliverables

### 1. One-Page Email to a Clinician (Stand-out Item)

Prepare a concise explanation for a neurologist or radiologist.  
Topics to include:

- What the algorithm does  
- Expected accuracy (Dice = 0.90)  
- Example segmentation slices  
- Limitations (resolution, cropping, anatomical variations)  
- How it can support their workflow  

### 2. Single-Class Segmentation Experiment

Since labels include anterior/posterior, try merging them into a single “hippocampus” class.

Compare:

- Dice performance  
- Convergence speed  
- Boundary accuracy  

### 3. Efficiency & Compute Notes

Discuss:

- GPU VRAM usage (≈4–6 GB typical)
- Why augmentations like flips, rotations help
- Why color jitter/brightness shifts **do NOT** help on MRIs
- Patch-based vs full-volume training

### 4. Best & Worst Performing Volumes

Using logs:

- Identify the volumes with best/worst Dice
- Discuss:
  - Noise
  - Cropping differences
  - Shape variation
  - Label quality

---

## Folder Structure for Submission

```
section2/
 ├── out/
 │    ├── model.pth
 │    ├── results.json
 │    ├── train_loss.png (screenshot)
 │    ├── val_loss.png   (screenshot)
 │    ├── predictions.png
 │    └── README.md  (this file)
 ├── src/
 │    ├── run_ml_pipeline.py
 │    ├── UNetExperiment.py
 │    ├── UNetInferenceAgent.py
 │    ├── SlicesDataset.py
 │    ├── HippocampusDatasetLoader.py
 │    ├── utils.py
 │    ├── volume_stats.py
 │    └── RecursiveUNet.py
```

---

## Final Notes

This README contains all required explanations and instructions for successful grading in Section 2:

- End-to-end training pipeline
- How to run the model
- Test report description
- Model + TensorBoard artifacts
- Stand-out options for bonus credit
