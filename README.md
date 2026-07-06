# 🧠 Brain Tumor Segmentation

A Streamlit application that performs automatic brain tumor segmentation from MRI images using a **U-Net semantic segmentation model**.

The application predicts the tumor region and displays the generated segmentation mask.

---

# 📖 Overview

Medical image segmentation helps radiologists identify tumor boundaries accurately.

This project uses a U-Net convolutional neural network trained on MRI images to generate pixel-level tumor masks.

---

# ✨ Features

- Upload grayscale MRI images
- Automatic tumor segmentation
- Pixel-level prediction mask
- Interactive Streamlit interface
- Real-time inference

---

# 🏗 Workflow

```
Upload MRI
      │
      ▼
Image Preprocessing
      │
      ▼
U-Net Model
      │
      ▼
Predicted Mask
      │
      ▼
Display Segmentation
```

---

# 🛠 Technologies

- Python
- TensorFlow
- Keras
- U-Net
- Streamlit
- NumPy
- Pillow

---

# 📂 Project Structure

```
Brain-Segmentation/

│── app.py

│── model/
    └── unet_model.h5

│── requirements.txt

│── README.md
```

---

# 🚀 Installation

```bash
git clone https://github.com/bassmaibrahim/Brain-Segmentation.git

cd Brain-Segmentation
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run

```bash
streamlit run app.py
```
---

# 🔮 Future Improvements

- Attention U-Net
- U-Net++
- Multi-class segmentation
- Grad-CAM visualization
- DICOM support
- Docker deployment
- Cloud deployment
