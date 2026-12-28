import os
import h5py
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

    # Extract all saved weight arrays from the legacy HDF5 file by exact tensor name
    saved_weights = {}
    with h5py.File(MODEL_PATH, "r") as f:
        weights_group = f["model_weights"]
        def collect(name, obj):
            if isinstance(obj, h5py.Dataset):
                # Store by short suffix (e.g. 'Conv1/kernel:0' or 'dense/kernel:0')
                parts = name.split("/")
                key = "/".join(parts[-2:]) if len(parts) >= 2 else name
                saved_weights[key] = obj[()]
        weights_group.visititems(collect)

    # Match weights into our reconstructed Keras 3 model
    for layer in [base_model] + model.layers[1:]:
        sublayers = layer.layers if hasattr(layer, "layers") else [layer]
        for sub in sublayers:
            if not sub.weights:
                continue
            new_w = []
            for w in sub.weights:
                w_name = w.name.split(":")[0]
                short_key = f"{sub.name}/{w_name}"
                # Find matching dataset in HDF5
                match = None
                for k, arr in saved_weights.items():
                    if k.split(":")[0] == short_key and arr.shape == tuple(w.shape):
                        match = arr
                        break
                new_w.append(match if match is not None else w.numpy())
            sub.set_weights(new_w)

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
