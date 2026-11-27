# Road Crack Detection and Maintenance Advisor - Streamlit web app
# Student project (Deep Learning, Vizja University) - Emir Anis
import json
import os

import numpy as np
import requests
import onnxruntime as ort
import streamlit as st
from huggingface_hub import InferenceClient, hf_hub_download
from PIL import Image

IMG_SIZE = 128
MODEL_REPO = "Emiraniis/road-crack-mobilenetv2"   # Hugging Face model repo with crack_model.onnx
# LLM: Google Gemini (free API key) through its OpenAI-compatible endpoint.
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GEMINI_MODELS = ["gemini-flash-latest", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-2.5-flash"]
# Fallback: open models on Hugging Face Inference Providers (needs HF credits).
HF_MODELS = ["meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen3-8B", "openai/gpt-oss-20b"]


@st.cache_resource
def load_model():
    # the model is small enough to keep in memory; download it once from Hugging Face
    path = "crack_model.onnx" if os.path.exists("crack_model.onnx") else hf_hub_download(MODEL_REPO, "crack_model.onnx")
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    with open("head.json") as f:
        weights = np.array(json.load(f)["dense_w"], dtype=np.float32)   # weights of the last Dense layer
    return session, weights


def get_secret(name):
    try:
        return st.secrets[name]
    except Exception:
        return os.getenv(name)


def analyze(image: Image.Image):
    """Returns crack probability, heatmap (0..1, 128x128), damaged area % and the resized image."""
    session, weights = load_model()
    img = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32)[None, ...]          # (1,128,128,3), values 0..255
    outputs = dict(zip([o.name for o in session.get_outputs()], session.run(None, {"image": x})))
    prob = float(outputs["prob"][0][0])
    features = outputs["features"][0]                          # (4,4,1280) last MobileNetV2 feature map

    # Grad-CAM: for global average pooling + one dense layer the gradient of each channel
    # is proportional to its dense weight, so the heatmap is the weighted sum of the feature maps
    cam = np.maximum(features @ weights, 0)
    cam = cam / (cam.max() + 1e-8)
    cam = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)) / 255.0

    is_crack = prob > 0.5
    area = float((cam > 0.5).mean() * 100) if is_crack else 0.0
    return prob, cam, area, np.asarray(img)


def overlay(img, cam):
    heat = np.stack([cam, np.zeros_like(cam), 1 - cam], axis=-1) * 255     # red = crack, blue = no crack
    return (0.6 * img + 0.4 * heat).astype(np.uint8)


def ask_gemini(key, prompt):
    last_error = None
    for model in GEMINI_MODELS:
        try:
            r = requests.post(GEMINI_URL, headers={"Authorization": f"Bearer {key}"}, timeout=60,
                              json={"model": model, "max_tokens": 1000,
                                    "messages": [{"role": "user", "content": prompt}]})
            if r.status_code == 200:
                text = r.json()["choices"][0]["message"]["content"]
                if text and text.strip():
                    return text.strip(), model
            last_error = f"HTTP {r.status_code}"
        except Exception as e:
            last_error = type(e).__name__
    return None, last_error


def ask_hf(token, prompt):
    client = InferenceClient(token=token)
    last_error = None
    for model in HF_MODELS:
        try:
            out = client.chat_completion(model=model, messages=[{"role": "user", "content": prompt}], max_tokens=200)
            text = out.choices[0].message.content
            if text and text.strip():
                return text.strip(), model
        except Exception as e:
            last_error = type(e).__name__
    return None, last_error


def advice(label, prob, area):
    """Returns (suggestion text, model name or None)."""
    prompt = (f"A road inspection model looked at a photo. Result: {label}, "
              f"crack probability {prob:.0%}, estimated damaged area {area:.0f}% of the photo. "
              "In 3 short sentences for a city maintenance worker: say how urgent the repair is, "
              "what to do next, and remind that a person must confirm the result.")
    errors = []
    gemini_key, hf_token = get_secret("GEMINI_API_KEY"), get_secret("HF_TOKEN")
    if gemini_key:
        text, info = ask_gemini(gemini_key, prompt)
        if text:
            return text, f"{info} (Google Gemini API)"
        errors.append(f"Gemini: {info}")
    if hf_token:
        text, info = ask_hf(hf_token, prompt)
        if text:
            return text, f"{info} (Hugging Face Inference Providers)"
        errors.append(f"Hugging Face: {info}")
    if not errors:
        return "LLM is not connected (no API key in the app secrets).", None
    return "LLM is not available right now (" + "; ".join(errors) + ").", None


st.set_page_config(page_title="Road Crack Detection", page_icon="🛣️")
st.title("🛣️ Road Crack Detection and Maintenance Advisor")
st.write("Upload a photo of a road or concrete surface. The model says if there is a crack and shows where. "
         "A language model then gives a short maintenance suggestion.")
st.caption("Student project (Deep Learning, Vizja University) by Emir Anış. A person must always check the result.")

uploaded = st.file_uploader("Road or concrete photo", type=["jpg", "jpeg", "png"])
if uploaded is not None:
    image = Image.open(uploaded)
    with st.spinner("Analyzing..."):
        prob, cam, area, small = analyze(image)
    label = "Crack" if prob > 0.5 else "No crack"

    col1, col2 = st.columns(2)
    col1.image(image, caption="Uploaded photo", width="stretch")
    col2.image(overlay(small, cam), caption="Heatmap (red = where the model sees a crack)", width="stretch")

    if label == "Crack":
        st.error(f"**{label}** — crack probability {prob:.0%}, estimated damaged area {area:.0f}%")
    else:
        st.success(f"**{label}** — crack probability {prob:.0%}")

    with st.spinner("Asking the LLM for a maintenance suggestion..."):
        st.subheader("Maintenance suggestion (LLM)")
        text, model_used = advice(label, prob, area)
        st.write(text)
        if model_used:
            st.caption(f"Model: {model_used}")

with st.expander("About the model"):
    st.markdown(
        "- **Model:** MobileNetV2 (transfer learning, ImageNet weights), trained on the Kaggle *Surface Crack Detection* "
        "dataset (8,000 images, crack / no crack). Test accuracy **99.7%** (baseline CNN: 98.1%).\n"
        "- **Heatmap:** Grad-CAM on the last convolutional feature map. The damaged area is a rough estimate.\n"
        "- **LLM:** Google Gemini (Flash) through the Gemini API; open models on Hugging Face as a fallback.\n"
        "- **Limitations:** the training photos are clean concrete surfaces; shadows, water or paint lines on real roads "
        "can confuse the model."
    )
