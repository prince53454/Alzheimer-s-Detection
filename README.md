<!--STYLE-START-->
<div align="center">

<img src="https://raw.githubusercontent.com/prince53454/prince53454/main/assets/banner.svg" width="100%"/>

# ⟦ Alzheimer-s-Detection ⟧

![status](https://img.shields.io/badge/STATUS-ONLINE-00ff9c?style=for-the-badge&labelColor=020806)
![stars](https://img.shields.io/github/stars/prince53454/Alzheimer-s-Detection?style=for-the-badge&labelColor=020806&color=ff2d2d)

<img src="https://raw.githubusercontent.com/prince53454/prince53454/main/assets/divider.svg" width="100%"/>

</div>
<!--STYLE-END-->

# Alzheimer's MRI Classification

[![Live Demo](https://img.shields.io/badge/🚀_LIVE_DEMO-Click_Here_&_Use-brightgreen?style=for-the-badge&labelColor=0d1117)](https://alzheimer-s-detection-wi4c.onrender.com/)

> **⬆️ Click the button above to launch the live Alzheimer's Diagnostic AI Portal!**
> Upload any brain MRI and get instant classification with Grad-CAM explainability.

---

Deep learning model for classifying brain MRI scans into Alzheimer's disease stages using **ResNet50 transfer learning** with **Grad-CAM explainability**.

---

## 🔗 Live Detection App

### 👉 [Open Alzheimer's Diagnostic AI Portal](https://alzheimer-s-detection-wi4c.onrender.com/)

> **Permanent link — open it anytime to run detection without regenerating links!**
> ⚠️ First visit after inactivity takes ~30s to wake up (free tier).

### Quick Deploy to Get Your Own Instance (Free)

1. **Go to [render.com](https://render.com)** and sign up (free)
2. **Click "New +" → "Web Service"**
3. **Connect your GitHub repo**: `https://github.com/prince53454/Alzheimer-s-Detection`
4. **Configure the service**:
   - **Name**: `alzheimer-detection`
   - **Runtime**: `Python 3`
   - **Plan**: `Free`
5. **Click "Create Web Service"** and wait ~3-5 minutes — done!

> 💡 **The app is live 24/7 for free. No more expired links!**
> ⚠️ Free tier spins down after 15 min of inactivity — first load takes ~30 sec.

### Source Code
GitHub: https://github.com/prince53454/Alzheimer-s-Detection

---

## Classes
| Class | Description |
|-------|-------------|
| NonDemented | Healthy control |
| VeryMildDemented | Very mild cognitive impairment |
| MildDemented | Mild Alzheimer's |
| ModerateDemented | Moderate Alzheimer's |

## Project Structure
```
Alzheimer's detection/
├── data.py          # Dataset loading, preprocessing, class weights
├── model.py         # ResNet50 model definition and training
├── evaluate.py      # Evaluation metrics, Grad-CAM, visualizations
├── app.py           # Gradio web interface for inference
├── train.py         # Main training pipeline (entry point)
├── requirements.txt # Python dependencies
└── README.md        # This file
```

## Setup

```bash
pip install -r requirements.txt
```

## Training

### Option 1: From zip file
```bash
python train.py --zip_path /path/to/archive.zip
```

### Option 2: From extracted directories
```bash
python train.py --train_dir /path/to/AugmentedAlzheimerDataset --test_dir /path/to/OriginalDataset
```

### Option 3: Default paths (extract zip to DATASEt/ first)
```bash
python train.py
```

## Running the Web App Locally

The web app uses `model.onnx` and attempts `model.tflite` if ONNX cannot load
(a TFLite runtime must also be installed for that fallback). Training writes
`resnet_normalized.h5`, but the web app does not load that H5 file directly;
replacing it alone will not update deployed predictions.

```bash
python app.py
```

This launches a Gradio interface at **http://127.0.0.1:8080** where you can upload brain MRI images and get predictions.

> 💡 For a **permanent, always-accessible link**, deploy to Hugging Face Spaces using the instructions above.

## Google Colab

Upload `train.ipynb` to Google Colab and run all cells. The notebook handles:
- Google Drive mounting and dataset extraction
- Model training with class-weighted loss
- Evaluation with confusion matrix and classification report
- Grad-CAM visualizations
- Gradio web app for inference

## Key Features
- **ResNet50 Transfer Learning**: Pre-trained on ImageNet, fine-tuned on brain MRIs
- **Class-Weighted Training**: Handles severe class imbalance (ModerateDemented is rare)
- **Grad-CAM Explainability**: Visual heatmaps showing which brain regions the model focuses on
- **Gradio Web Interface**: Easy-to-use browser-based prediction tool

## Results
The repository previously reported approximately 94% accuracy and 1.00
ModerateDemented recall on its supplied test folder. These figures have not been
independently reproduced or verified against the ONNX/TFLite artifacts used by
the app. The training setup uses an augmented training folder and an original
test folder without a patient-level split or augmentation-overlap check, so
these scores should not be treated as evidence of generalization to new scans.
