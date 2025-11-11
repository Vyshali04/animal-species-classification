import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="Animal Species Classifier",
    page_icon="🐾",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# -------------------- CUSTOM CSS --------------------
page_bg = """
<style>
body {
    background: linear-gradient(135deg, #ffffff 0%, #d8e9ff 100%);
    font-family: 'Arial', sans-serif;
}
.header {
    text-align: center;
    padding-top: 10px;
}
.upload-box {
    border: 2px dashed #4a90e2;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    color: #4a4a4a;
    background-color: #ffffff;
}
.pred-box {
    padding: 20px;
    border-radius: 12px;
    background-color: #ffffff;
    border: 2px solid #4a90e2;
    text-align: center;
    margin-top: 20px;
}
</style>
"""
new_styles = """
<style>
/* Main Container */
div.block-container {
    padding-top: 1rem;
    padding-bottom: 1rem;
}

/* Upload Box */
.upload-box {
    border: 2px dashed #8aa3ff;
    border-radius: 18px;
    padding: 25px;
    background: #ffffffcc;
    backdrop-filter: blur(6px);
}

/* Prediction Card */
.pred-box {
    padding: 25px;
    border-radius: 16px;
    background: #ffffffcc;
    border: 2px solid #6F9CEB;
    backdrop-filter: blur(6px);
    margin-top: 15px;
}

/* Page Background */
body {
    background: linear-gradient(135deg, #EAF6FF, #D6E5FA);
    font-family: 'Segoe UI', sans-serif;
}
</style>
"""
st.markdown(new_styles, unsafe_allow_html=True)

st.markdown(page_bg, unsafe_allow_html=True)

# -------------------- LOAD MODEL --------------------
model = tf.keras.models.load_model("animal_cnn_model.h5")

# -------------------- CLASS LABELS --------------------
labels = [
    "Bear", "Bird", "Cat", "Cow", "Deer", "Dog", "Dolphin", "Elephant",
    "Giraffe", "Horse", "Kangaroo", "Lion", "Panda", "Tiger", "Zebra"
]

# -------------------- UI HEADER --------------------
# st.markdown("<h1 class='header'>🐾 Animal Species Classification</h1>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center;">
    <h1 style="color:#2D4263; font-size: 42px; font-weight: 700; margin-bottom: 5px;">
        🐾 Animal Species Classifier
    </h1>
    <h3 style="color:#576F72; font-weight: 400; margin-top: -10px;">
        Upload an image to let the model recognize the animal species 
    </h3>
    <hr style="border: 0; height: 2px; background: #A3CEF1; margin-top: 15px;">
</div>
""", unsafe_allow_html=True)


# -------------------- FILE UPLOADER --------------------
with st.container():
    uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"])

# -------------------- PREDICTION LOGIC --------------------
if uploaded_file is not None:
    st.markdown("<div class='upload-box'>✅ Image Uploaded Successfully!</div>", unsafe_allow_html=True)
    
    img = image.load_img(uploaded_file, target_size=(128, 128))
    st.image(img, caption="Uploaded Image", width=300)

    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)

    # -------------------- DISPLAY RESULT --------------------
    st.markdown(f"""
    <div class='pred-box'>
        <h2>Prediction: <b>{labels[class_index]}</b></h2>
        <h3>Confidence: {confidence * 100:.2f}%</h3>
    </div>
    """, unsafe_allow_html=True)
