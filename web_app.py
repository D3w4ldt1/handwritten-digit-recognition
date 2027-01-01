# Web App for Handwritten Digit Recognition

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from streamlit_drawable_canvas import st_canvas

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🔢",
    layout="centered"
)

st.title("Handwritten Digit Recognition")
st.write("Draw a digit from 0 to 9 below.")

if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = 0

# Drawing canvas
canvas_result = st_canvas(
    fill_color="black",
    stroke_width=16,
    stroke_color="white",
    background_color="black",
    width=280,
    height=280,
    drawing_mode="freedraw",
    key=f"canvas_{st.session_state.canvas_key}",
    return_image_data=True,
)

if st.button("Clear"):
    st.session_state.canvas_key += 1
    st.session_state.prediction = None
    st.rerun()


# Load the trained neural network
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("digit_model.keras")

model = load_model()

# Prediction button
if st.button("Predict"):
    if canvas_result.image_data is None:
        st.warning("Draw a digit first!")
    else:
        image = Image.fromarray(
            canvas_result.image_data.astype("uint8")
        ).convert("L")

        # Find the digit
        bbox = image.getbbox()

        if bbox is None:
            st.warning("Draw a digit first!")
        else:
            cropped_image = image.crop(bbox)
            cropped_image.thumbnail((20, 20))

            final_image = Image.new("L", (28, 28), 0)

            x = (28 - cropped_image.width) // 2
            y = (28 - cropped_image.height) // 2

            final_image.paste(cropped_image, (x, y))

            image_array = np.array(final_image) / 255.0
            image_array = image_array.reshape(1, 784)

            predictions = model.predict(image_array, verbose=0)

            predicted_digit = np.argmax(predictions)
            confidence = np.max(predictions) * 100

            st.success(f"Prediction: {predicted_digit}")
            st.write(f"Confidence: {confidence:.2f}%")
