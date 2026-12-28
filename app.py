import os
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import MobileNetV2

IMG_WIDTH, IMG_HEIGHT = 150, 150
NUM_CLASSES = 2
MODEL_PATH = "ConJen_model.hdf5"

@st.cache_resource
def load_model():
    base_model = MobileNetV2(
        input_shape=(IMG_WIDTH, IMG_HEIGHT, 3),
        include_top=False,
        weights=None
    )
    model = keras.Sequential([
        base_model,
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(NUM_CLASSES, activation="softmax")
    ])
    model.build((None, IMG_WIDTH, IMG_HEIGHT, 3))
    model.load_weights(MODEL_PATH)
    return model

def predict_image_class(model, image_file):
    img = keras.preprocessing.image.load_img(image_file, target_size=(IMG_WIDTH, IMG_HEIGHT))
    img_array = keras.preprocessing.image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    predictions = model.predict(img_array)
    return "Conjoined Twins" if np.argmax(predictions[0]) == 1 else "Healthy Baby"

st.title("Con-Jen: Prenatal Ultrasound Classifier")

if not os.path.exists(MODEL_PATH):
    st.error(f"Model file '{MODEL_PATH}' not found.")
else:
    uploaded_file = st.file_uploader("Upload an ultrasound image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        with st.spinner("Running inference..."):
            model = load_model()
            result = predict_image_class(model, uploaded_file)
        st.success(f"Predicted Class: {result}")
