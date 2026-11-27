# Road Crack Detection and Maintenance Advisor

Deep Learning project, Vizja University (2026/27) — **Emir Anış**
Project #48 from leadingindia.ai ("Road Crack Segmentation"), adapted to crack detection with a heatmap.

**Live app:** https://road-crack-emir.streamlit.app

## What it does
1. You upload a photo of a road or concrete surface.
2. A CNN says if there is a crack (with a probability).
3. A Grad-CAM heatmap shows where the crack is, and the app estimates the damaged area.
4. A language model (Google Gemini Flash through the Gemini API) writes a short maintenance suggestion.

## Data
Kaggle [Surface Crack Detection](https://www.kaggle.com/datasets/arunrk7/surface-crack-detection): 40,000 concrete images (227×227), two classes (crack / no crack).
I used 4,000 images per class, resized to 128×128, split 70% train / 15% validation / 15% test. Data augmentation: random flip, rotation and zoom.

## Models and results (test set, 1,184 images)
| Model | Accuracy | Precision (crack) | Recall (crack) | F1 (crack) |
|---|---|---|---|---|
| Baseline CNN (3 conv blocks) | 98.1% | 96.9% | 99.3% | 98.1% |
| **MobileNetV2** (transfer learning, frozen base) | **99.7%** | 99.8% | 99.6% | 99.7% |

MobileNetV2 made only 3 mistakes (1 false alarm, 2 missed cracks).

| Baseline CNN | MobileNetV2 |
|---|---|
| ![](images/confusion_baseline.png) | ![](images/confusion_mobilenetv2.png) |

### Grad-CAM heatmaps
![](images/gradcam_examples.png)

For the crack photos the heatmap is on the crack line; for the photos without a crack the estimated area is 0%.

## Repository
- `notebook/Road_Crack_Detection_Emir_Anis.ipynb` — training and evaluation (Google Colab / TensorFlow)
- `streamlit_app.py` — the web app
- `head.json` — weights of the last layer, used to draw the heatmap
- The trained model (`crack_model.onnx`, MobileNetV2 exported to ONNX) is on Hugging Face: [Emiraniis/road-crack-mobilenetv2](https://huggingface.co/Emiraniis/road-crack-mobilenetv2). The app downloads it on start.

## Run locally
```
pip install -r requirements.txt
streamlit run streamlit_app.py
```
For the LLM suggestion set a Gemini API key as `GEMINI_API_KEY` (environment variable or Streamlit secret). Optional fallback: `HF_TOKEN` for Hugging Face Inference Providers.

## Limitations
The training photos are clean concrete surfaces, so shadows, water or paint lines on real roads can confuse the model. The heatmap is coarse (4×4 feature map), so the damaged area is only a rough estimate. A person must always check the result.
