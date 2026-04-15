# Satellite Object Detection using YOLOv8 with Image Tiling

A deep learning project for detecting objects in high-resolution satellite imagery using YOLOv8, enhanced with a tiling-based preprocessing pipeline to improve small object detection.

---

## Overview

Satellite images contain small, dense, and complex objects (vehicles, ships, etc.) that are difficult to detect when resized.

This project introduces an **image tiling approach** to preserve spatial resolution and improve detection performance.

---

## Key Features

- YOLOv8-based object detection
- Image tiling for small object detection (**novel contribution**)
- Transfer learning using pretrained weights
- Multi-class detection (20 DIOR classes)
- Streamlit-based UI for image/video inference
- Deployment-ready (Hugging Face Spaces compatible)

---

## Novelty

Instead of resizing entire satellite images, we split them into smaller **640×640 tiles**, ensuring small objects remain visible and detectable.

---

## Model Architecture

The model follows YOLOv8 architecture:

- Backbone (CSPDarknet + C2f) → Feature extraction
- Neck (FPN + PAN) → Multi-scale feature fusion
- Head (Decoupled Detection) → Bounding box + classification
- NMS → Final detection filtering

---

## Dataset

- Dataset: DIOR (Dataset for Object Detection in Optical Remote Sensing Images)
- Number of Classes: 20
- Original Image Size: 800×800

---

## Preprocessing: Image Tiling

### Steps:
1. Load satellite image
2. Split into 640×640 tiles
3. Filter bounding boxes inside each tile
4. Convert annotations to YOLO format
5. Save tiles and labels

---

##  Dataset Structure
dior_tiled/
├── images/
│ ├── train/
│ ├── val/
├── labels/
├── train/
├── val/


---

##  Training

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    lr0=0.001,
    batch=4
)
---

### Training Strategy
Transfer Learning (pretrained YOLOv8 weights)
Fine-tuning on DIOR dataset
Training on tiled images

---

### Results
Metric	Value
mAP@0.5	0.87
mAP@0.5:0.95	0.68
Precision	~0.95
Recall	~0.80

---

### Streamlit UI

Features:

Upload image or video
Real-time object detection
Bounding boxes with labels
Smooth UI for inference

---

### Deployment

This project can be deployed on:

Hugging Face Spaces
Local Streamlit app

---

## Installation

Make sure you are using:

      Python 3.10.7
CUDA-enabled PyTorch (if using GPU)

---

Install dependencies:

      pip install -r requirements.txt

 Run Locally
streamlit run app.py

---
 Requirements

See requirements.txt

 Key Learnings
Importance of preprocessing in deep learning
Handling small object detection in satellite imagery
Understanding YOLOv8 architecture
Model deployment with UI

---
### Future Improvements
Overlapping tiling for boundary objects
Data augmentation
Using larger YOLO models (yolov8m/l)
Real-time drone integration

---

 Author

Niranjan Tiwari
