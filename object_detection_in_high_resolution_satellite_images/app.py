import streamlit as st
from ultralytics import YOLO
import tempfile
import cv2
import numpy as np
from PIL import Image

# ------------------------------
# CONFIG
# ------------------------------
st.set_page_config(page_title="Satellite Detection", layout="wide")

# ------------------------------
# LOAD MODEL
# ------------------------------
model = YOLO("runs/detect/train8/weights/best.pt")

# ------------------------------
# SIDEBAR
# ------------------------------
st.sidebar.title("⚙️ Settings")

confidence = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.25)
show_heatmap = st.sidebar.checkbox("Show Attention Heatmap", True)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Model Info")
st.sidebar.write("Model: YOLOv8")
st.sidebar.write("Dataset: DIOR")
st.sidebar.write("Classes: 20")

# ------------------------------
# MAIN TITLE
# ------------------------------
st.title("🚀 Satellite Object Detection Dashboard")
st.markdown("Detect objects in satellite imagery using YOLOv8")

# ------------------------------
# FILE UPLOAD
# ------------------------------
uploaded_file = st.file_uploader("Upload Image / Video", type=["jpg", "png", "jpeg", "webp", "mp4"])

# ------------------------------
# HEATMAP FUNCTION
# ------------------------------
def generate_heatmap(image, results):
    heatmap = np.zeros((image.height, image.width), dtype=np.float32)
    boxes = results[0].boxes.xyxy.cpu().numpy()

    for box in boxes:
        x1, y1, x2, y2 = map(int, box)
        heatmap[y1:y2, x1:x2] += 1

    heatmap = heatmap / (heatmap.max() + 1e-8)
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    image_np = np.array(image)
    overlay = cv2.addWeighted(image_np, 0.6, heatmap, 0.4, 0)

    return overlay

# ------------------------------
# PROCESS FILE
# ------------------------------
if uploaded_file:

    file_type = uploaded_file.type

    col1, col2 = st.columns(2)

    # ---------------- IMAGE ----------------
    if "image" in file_type:

        image = Image.open(uploaded_file).convert("RGB")

        with col1:
            st.subheader("📷 Original Image")
            st.image(image, use_column_width=True)

        # Prediction
        results = model.predict(image, conf=confidence)
        detected_img = results[0].plot()

        with col2:
            st.subheader("🎯 Detection Output")
            st.image(detected_img, use_column_width=True)

        # ---------------- CLASS STATS ----------------
        st.subheader("📊 Detection Summary")

        class_ids = results[0].boxes.cls.cpu().numpy()
        names = model.names

        class_counts = {}
        for cid in class_ids:
            name = names[int(cid)]
            class_counts[name] = class_counts.get(name, 0) + 1

        st.write(class_counts)

        # ---------------- HEATMAP ----------------
        if show_heatmap:
            st.subheader("🔥 Attention Heatmap")
            heatmap_img = generate_heatmap(image, results)
            st.image(heatmap_img, use_column_width=True)

        # ---------------- DOWNLOAD ----------------
        st.download_button(
            label="📥 Download Result Image",
            data=cv2.imencode('.png', detected_img)[1].tobytes(),
            file_name="detection.png",
            mime="image/png"
        )

    # ---------------- VIDEO ----------------
    elif "video" in file_type:

        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())

        cap = cv2.VideoCapture(tfile.name)
        stframe = st.empty()

        st.subheader("🎥 Video Detection")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model.predict(frame, conf=confidence)
            annotated_frame = results[0].plot()

            stframe.image(annotated_frame, channels="BGR")

        cap.release()