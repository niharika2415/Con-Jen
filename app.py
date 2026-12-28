import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow import keras

IMG_WIDTH, IMG_HEIGHT = 150, 150

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("ConJen_model.hdf5")

def predict_image_class(model, image_file):
    img = keras.preprocessing.image.load_img(image_file, target_size=(IMG_WIDTH, IMG_HEIGHT))
    img_array = keras.preprocessing.image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    predictions = model.predict(img_array)
    return "Conjoined Twins" if np.argmax(predictions[0]) == 1 else "Healthy Baby"

st.title("Con-Jen: Prenatal Ultrasound Classifier")
uploaded_file = st.file_uploader("Upload an ultrasound image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    with st.spinner("Loading model and running inference..."):
        model = load_model()
        result = predict_image_class(model, uploaded_file)
    st.success(f"Predicted Class: {result}")
