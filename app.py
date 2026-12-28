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

    # Collect all weight datasets from HDF5 keyed by (layer_name, weight_short_name)
    saved_weights = {}
    with h5py.File(MODEL_PATH, "r") as f:
        def collect(name, obj):
            if isinstance(obj, h5py.Dataset):
                parts = name.split("/")
                w_short = parts[-1].split(":")[0]  # e.g., 'kernel', 'bias', 'gamma', 'beta'
                # Check all parent group names for the layer name
                for parent in parts[:-1]:
                    saved_weights[(parent, w_short, obj.shape)] = obj[()]
        f["model_weights"].visititems(collect)

    loaded_count = 0
    for layer in [base_model] + model.layers[1:]:
        sublayers = layer.layers if hasattr(layer, "layers") else [layer]
        for sub in sublayers:
            if not sub.weights:
                continue
            new_w = []
            for w in sub.weights:
                w_short = w.name.split(":")[0].split("/")[-1]
                key = (sub.name, w_short, tuple(w.shape))
                if key in saved_weights:
                    new_w.append(saved_weights[key])
                    loaded_count += 1
                else:
                    new_w.append(w.numpy())
            sub.set_weights(new_w)

    return model, loaded_count

def predict_image_class(model, image_file):
    img = keras.preprocessing.image.load_img(image_file, target_size=(IMG_WIDTH, IMG_HEIGHT))
    img_array = keras.preprocessing.image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    predictions = model.predict(img_array)[0]
    label = "Conjoined Twins" if np.argmax(predictions) == 1 else "Healthy Baby"
    confidence = float(np.max(predictions)) * 100
    return label, confidence

st.title("Con-Jen: Prenatal Ultrasound Classifier")

if not os.path.exists(MODEL_PATH):
    st.error(f"Model file '{MODEL_PATH}' not found.")
else:
    uploaded_file = st.file_uploader("Upload an ultrasound image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        with st.spinner("Running inference..."):
            model, loaded_count = load_model()
            result, confidence = predict_image_class(model, uploaded_file)
        st.caption(f"Loaded {loaded_count} trained weight tensors from {MODEL_PATH}")
        st.success(f"Predicted Class: **{result}** ({confidence:.1f}% confidence)")
