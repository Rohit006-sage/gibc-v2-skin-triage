# Skin Lesion Triage Tool (HAM10000, GIBC V2 Track 02)

A research demo binary classifier for dermoscopy images, built around the public HAM10000 dataset. The model classifies lesions as benign or malignant and surfaces a Grad-CAM heatmap showing which regions of the image drove its prediction.

**This is a research prototype, not a medical device.** It has not been clinically validated or cleared by regulatory authorities and must not be used for medical diagnostic decisions or patient care.

## Problem statement

Skin cancer is among the most common cancers worldwide. Early detection improves outcomes, but dermatology capacity is limited, especially in resource-constrained settings. Automated triage of dermoscopy images can help prioritize cases for clinician review. HAM10000 provides 10,015 dermoscopy images across 7 diagnostic categories, which this project collapses into a binary benign-vs-malignant triage task.

## Proposed approach

- EfficientNet-B0 backbone (timm) with a binary classification head.
- Patient-grouped (lesion_id) stratified split to prevent patient identity leakage.
- Class imbalance handled via BCE with pos_weight; AdamW with cosine learning rate and early stopping.
- Test-time augmentation (horizontal flip) and temperature scaling (T = 3.72) for calibrated probabilities.
- Grad-CAM on the final convolutional layer for visual explainability.
- Optional multimodal ablation fusing image features with patient metadata (age, sex, anatomical site).

## Dataset description

- **HAM10000** ("Skin Cancer: MNIST: HAM10000"), Tschandl et al., 2018.
- 10,015 dermoscopy images across 7 diagnostic categories, mapped to binary triage risk (Benign vs Malignant).
- Distributed under CC BY-NC 4.0 (non-commercial research use).

Binary mapping: nv, bkl, df, vasc → benign (0); mel, bcc, akiec → malignant (1).

## Dataset preprocessing

- Metadata loaded from `HAM10000_metadata.csv` (lesion_id, image_id, dx, optional age/sex/localization).
- Patient-level grouping by lesion_id; a patient with any malignant lesion is grouped malignant.
- Patient-grouped 70/15/15 split (train/val/test) by image-row count, preserving class distribution within ~3 percentage points.
- Images resized and normalized per EfficientNet-B0 expectations via `src/transforms.py`.

Run: `python -m src.data` (expects `data/raw/HAM10000_metadata.csv` and the two image folders).

## Model architecture

- Backbone: EfficientNet-B0 (timm), binary head.
- Multimodal variant: CNN features + tabular MLP (age, sex, site; 17 features) fused before classification (`src/multimodal.py`).

## Training methodology

- Loss: BCE with pos_weight; optimizer AdamW; cosine LR; early stopping on val AUROC.
- Baseline: 10 epochs @ lr 1e-4; refined with 10 further epochs @ lr 1e-5 (cosine).
- Patient-stratified validation; best checkpoint by val AUROC.
- Run: `python -m src.train --metadata ... --image-dir ... --output-dir runs/baseline --arch efficientnet_b0 --epochs 10 --batch-size 32 --lr 1e-4`

## Data augmentation

- Training: RandAugment, random crop/flip, color jitter (see `src/transforms.py`).
- Validation/test: resize + center crop + normalize.

## Evaluation methodology

- Held-out test set (patient-grouped), 1,520 images.
- Metrics: AUROC, sensitivity/specificity at operating points, calibrated probabilities (temperature scaling on val set), TTA (original + horizontal flip).
- Operating points derived on val set, reported on test set.
- Run: `python -m src.evaluate --checkpoint runs/v3/best.pt --metadata ... --image-dir ... --output-dir runs/v3 --tta --calibrate`

## Experimental results

From `outputs/eval/test_metrics.json` (committed evaluation artifact):

| Metric | Value |
|---|---:|
| Test AUROC (TTA) | **0.911** |
| Temperature (calibration) | **T = 3.72** |
| Sensitivity at 90% specificity | **0.887** |
| Sensitivity at 95% specificity | 0.587 |
| Test set size | 1,520 (300 malignant, 1,220 benign) |

Multimodal fusion experiment (documented in `DEVPOST_FINAL.md`; no committed checkpoint): test AUROC **0.905** (sensitivity @ 95% spec 0.570).

These are retrospective research results on a public dataset, not clinical validation.

## Grad-CAM explainability

Grad-CAM overlays highlight regions contributing most to the prediction. Generate with:

```bash
python -m src.gradcam --checkpoint runs/baseline/best.pt --metadata data/raw/HAM10000_metadata.csv --image-dir data/raw/HAM10000_images_part_1 --image-dir data/raw/HAM10000_images_part_2 --output-dir outputs/gradcam
```

Examples committed under `outputs/gradcam/` (including `failures/`).

## Multimodal experiment (verified)

A variant fusing CNN features with patient tabular metadata (age, sex, anatomical site; 17 features) via a small MLP head (`src/multimodal.py`) reached test AUROC 0.905 (sensitivity @ 95% spec 0.570). This confirms the image-only model's strength and identifies metadata fusion as a promising extension. No checkpoint is committed for this variant; the result is documented in `DEVPOST_FINAL.md`.

## Technology stack

- Python 3.11
- PyTorch 2.x, torchvision
- timm (EfficientNet-B0 backbone)
- scikit-learn (StratifiedGroupKFold, AUROC, classification metrics)
- pandas, NumPy, Pillow, Matplotlib
- Streamlit (web demo)

## Repository structure

```
gibc-v2-skin-triage/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── src/
│   ├── data.py
│   ├── transforms.py
│   ├── model.py
│   ├── train.py
│   ├── resume.py
│   ├── multimodal.py
│   ├── evaluate.py
│   ├── gradcam.py
│   └── app.py
├── notebooks/
│   ├── README.md
│   └── kaggle_setup.py
├── docs/               (this repo uses DEVPOST_FINAL.md, DEMO_VIDEO_SCRIPT.md)
├── outputs/
│   ├── eval/
│   ├── gradcam/
│   └── samples/
├── models/
│   ├── best.pt
│   └── calibration.json
└── tests/              (none committed)
```

## Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Unix: source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset setup instructions

1. Download HAM10000 (Kaggle or Harvard Dataverse).
2. Place files so the layout matches:
   ```
   data/raw/HAM10000_metadata.csv
   data/raw/HAM10000_images_part_1/   (5000 .jpg)
   data/raw/HAM10000_images_part_2/   (5015 .jpg)
   ```
3. Run `python -m src.data` — expect three `[OK]` lines.

## Model training instructions

```bash
python -m src.train --metadata data/raw/HAM10000_metadata.csv --image-dir data/raw/HAM10000_images_part_1 --image-dir data/raw/HAM10000_images_part_2 --output-dir runs/baseline --arch efficientnet_b0 --epochs 10 --batch-size 32 --lr 1e-4
```

Fine-tune: `python -m src.resume ...` (10 epochs, lr 1e-5, cosine).

## Model evaluation instructions

```bash
python -m src.evaluate --checkpoint runs/v3/best.pt --metadata data/raw/HAM10000_metadata.csv --image-dir data/raw/HAM10000_images_part_1 --image-dir data/raw/HAM10000_images_part_2 --output-dir runs/v3 --tta --calibrate
```

## Streamlit application startup

```bash
streamlit run src/app.py
```

The app loads `models/best.pt` by default (falls back to `runs/v3/best.pt`), applies TTA + calibrated probabilities, and shows Grad-CAM.

## Screenshots and visualizations

- Evaluation plots: `outputs/eval/` (roc_curve.png, confusion_matrix.png, reliability_curve.png, training_curves.png, architecture.png).
- Grad-CAM examples: `outputs/gradcam/` and `outputs/gradcam/failures/`.
- Sample images: `outputs/samples/`.

## Limitations

- Single public dataset (HAM10000); no external or prospective validation.
- Class imbalance (19.7% malignant); operating points chosen on val set.
- Binary collapse loses the original 7-class granularity.
- Multimodal variant not deployed (no committed checkpoint).
- Research prototype only; not validated for clinical use.

## Ethical considerations

- Dataset is CC BY-NC 4.0; non-commercial research use only.
- De-identified data; no PHI used.
- Research demonstration prototype for GIBC V2 Hackathon. Not FDA-cleared and not a diagnostic device.
- **Binary classification vs clinical diagnosis:** the model outputs a benign/malignant probability for a dermoscopy image. It is not a diagnosis, does not replace dermatologist review, and is not cleared for patient care.

## License and citations

- Code: MIT License (see [LICENSE](LICENSE)).
- Dataset: HAM10000, CC BY-NC 4.0.
- Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161.

## Medical research disclaimer

This is a retrospective research prototype, NOT a clinically validated medical device. It does not diagnose, treat, or monitor patients. Do not use it for medical diagnostic decisions or patient care. Binary classification output is not a clinical diagnosis.