import streamlit as st
import numpy as np
import cv2
from PIL import Image
from change_detection import detect_changes
from metrics import calculate_metrics
from enhanced_metrics import calculate_enhanced_metrics
from export_utils import export_geotiff, export_geojson
from models import get_model_by_name
from losses import binary_crossentropy_loss, dice_loss, focal_loss
from utils import preprocess_image, allowed_file
import os

# Page config
st.set_page_config(page_title="Remote Sensing Change Detection", page_icon="🛰️", layout="wide")

st.title("AI-Driven Change Detection for Remote Sensing")
st.markdown("Upload before and after satellite images to detect and visualize changes.")

# Sidebar options
st.sidebar.header("Options")
use_nn = st.sidebar.checkbox("Use Neural Network", value=False)

method = "Change Vector Analysis (CVA)"
threshold = 0.15
model_name, model_threshold = None, 0.5

if use_nn:
    model_name = st.sidebar.selectbox("Choose Model", ["UNet", "ResNet-Change", "Simple CNN"])
    model_threshold = st.sidebar.slider("Prediction Threshold", 0.0, 1.0, 0.5, 0.01)
else:
    method = st.sidebar.selectbox("Change Detection Method", ["Image Differencing", "Normalized Difference", "Change Vector Analysis (CVA)"])
    threshold = st.sidebar.slider("Change Threshold", 0.0, 1.0, 0.15, 0.01)

# File upload
col1, col2 = st.columns(2)
before_img, after_img = None, None

with col1:
    st.subheader("Before Image")
    f1 = st.file_uploader("Upload before image", type=["png","jpg","jpeg","tif","tiff"])
    if f1 and allowed_file(f1.name):
        before_img = np.array(Image.open(f1).convert("RGB"))
        st.image(before_img, caption="Before", use_column_width=True)

with col2:
    st.subheader("After Image")
    f2 = st.file_uploader("Upload after image", type=["png","jpg","jpeg","tif","tiff"])
    if f2 and allowed_file(f2.name):
        after_img = np.array(Image.open(f2).convert("RGB"))
        st.image(after_img, caption="After", use_column_width=True)

# Processing
if before_img is not None and after_img is not None:
    if st.button("Run Detection"):
        before_p = preprocess_image(before_img)
        after_p = preprocess_image(after_img)

        if use_nn and model_name:
            model = get_model_by_name(model_name)
            st.info(f"Loaded model: {model_name}")
            # Placeholder prediction logic for deployable version
            change_map = cv2.absdiff(before_p, after_p).mean(axis=2) / 255.0
            change_mask = (change_map > model_threshold).astype(np.uint8)
        else:
            change_mask, change_map = detect_changes(before_p, after_p, method=method, threshold=threshold)

        st.subheader("Change Map")
        st.image(change_map, caption="Detected Change Map", use_column_width=True, channels="GRAY")

        # Metrics
        st.subheader("Metrics")
        basic = calculate_metrics(before_img, after_img, change_mask)
        st.json(basic)
        enhanced = calculate_enhanced_metrics(before_img, after_img, change_mask)
        st.json(enhanced)

        # Export
        os.makedirs("results/masks", exist_ok=True)
        os.makedirs("results/geotiffs", exist_ok=True)
        os.makedirs("results/geojsons", exist_ok=True)
        mask_path = f"results/masks/change_mask.png"
        cv2.imwrite(mask_path, change_mask * 255)
        st.success(f"Mask saved at {mask_path}")

        geo_tiff = export_geotiff(change_map, "results/geotiffs/change_map.tif")
        geo_json, _ = export_geojson(change_mask, "results/geojsons/change_map.geojson")
        st.success(f"Exports saved: {geo_tiff}, {geo_json}")