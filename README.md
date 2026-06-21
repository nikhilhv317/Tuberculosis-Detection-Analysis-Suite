# TB-AI: Tuberculosis Detection & Analysis Suite

**Comprehensive AI System for Tuberculosis Detection** featuring Classification, Object Detection, Grad-CAM Explainability, and Segmentation.

## Overview

A full-stack deep learning solution for **Tuberculosis (TB)** analysis in chest X-rays. The system supports multiple computer vision tasks to assist radiologists in accurate and explainable diagnosis.

## Features

### 1. Classification
- Binary & Multi-class TB classification (Normal vs TB / Active vs Latent / etc.)
- High-accuracy models (CNNs, Vision Transformers)

### 2. Detection
- Bounding box detection of TB manifestations (cavities, infiltrates, nodules, etc.)
- Models: YOLOv8, Faster R-CNN, Detectron2

### 3. Explainability - Grad-CAM
- Visual explanations highlighting regions of interest
- Grad-CAM / Grad-CAM++ heatmaps overlaid on X-rays
- Helps build trust in clinical settings

### 4. Segmentation
- Pixel-level segmentation of TB-affected regions
- Models: U-Net, DeepLabV3+, Segment Anything Model (SAM) variants

## Tech Stack

- **Framework**: PyTorch, PyTorch Lightning
- **Detection**: YOLOv8, Faster R-CNN
- **Segmentation**: U-Net, DeepLabV3+
- **Explainability**: Grad-CAM, Grad-CAM++
- **Backend**: FastAPI / Flask (optional)
- **Frontend**: Streamlit or Gradio (for demo)
- **Visualization**: OpenCV, Matplotlib, Plotly
