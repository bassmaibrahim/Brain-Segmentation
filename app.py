import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
import os


st.set_page_config(
    page_title="Brain Tumor Segmentation",
    layout="centered",  
    initial_sidebar_state="collapsed"
)


@st.cache_resource
def load_model():
    return tf.keras.models.load_model("model/unet_model.h5", compile=False)

model = load_model()


def preprocess_image(image, target_size=(128, 128)):
    image = image.resize(target_size)
    image = image.convert("L")  
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=(0, -1))  
    return img_array

st.markdown("<h2 style='text-align: center; font-weight: bold;'>Brain Tumor Segmentation</h2>", unsafe_allow_html=True)
st.markdown("Upload a grayscale MRI image to view the segmentation result.")


uploaded_file = st.file_uploader("Upload MRI", type=["png", "jpg", "jpeg", "tif"])
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded MRI", width=250)

    with st.spinner("Segmenting..."):
        input_image = preprocess_image(image)
        prediction = model.predict(input_image)[0]
        mask = (prediction > 0.5).astype(np.uint8) * 255
        mask_img = Image.fromarray(mask.squeeze()).convert("L")

        st.markdown("### Predicted Mask")
        st.image(mask_img, caption="🧾 Segmentation Output", width=250)
