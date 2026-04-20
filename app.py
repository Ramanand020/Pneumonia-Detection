import streamlit as st
import numpy as np
from PIL import Image, ImageOps
from keras.models import load_model

model = load_model('our_model.h5')

st.title("🫁 Pneumonia Detection")

file = st.file_uploader("Upload Chest X-ray Image")

if file is not None:
    img = Image.open(file)

    # ✅ SAME AS TRAINING CODE
    img = ImageOps.pad(img, (224, 224), method=Image.Resampling.LANCZOS, color='black')
    img = img.convert('RGB')

    st.image(img, caption="Uploaded Image")

    img = np.array(img)
    img = img / 255.0

    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)

    st.write("Raw:", pred)

    # Adjust label order if needed
    labels = ['NORMAL', 'PNEUMONIA']

    result = labels[np.argmax(pred)]
    confidence = np.max(pred) * 100

    if result == "PNEUMONIA":
        st.error(f"Result: {result} ({confidence:.2f}%)")
    else:
        st.success(f"Result: {result} ({confidence:.2f}%)")