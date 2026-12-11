
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import pandas as pd

st.set_page_config(
    page_title="PPE Detection System",
    page_icon="🦺",
    layout="wide"
)

st.title("🦺 PPE Detection System")
st.write("AI-powered Personal Protective Equipment Detection using YOLOv8")

@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

st.success("YOLOv8 model loaded successfully!")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

confidence = st.slider(
    "Confidence Threshold",
    0.1, 1.0, 0.25, 0.05
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    results = model.predict(
        image,
        conf=confidence,
        verbose=False
    )

    annotated_image = results[0].plot()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Detection Results")
        st.image(
            annotated_image[:, :, ::-1],
            use_container_width=True
        )

    detections = results[0].boxes

    st.subheader("Detected Objects")

    if len(detections) > 0:

        data = []

        for box in detections:
            class_id = int(box.cls[0])
            confidence_score = float(box.conf[0])

            data.append({
                "Object": model.names[class_id],
                "Confidence": f"{confidence_score:.2%}"
            })

        st.dataframe(
            pd.DataFrame(data),
            use_container_width=True
        )

        st.success(f"Detected {len(detections)} objects!")

    else:
        st.warning("No PPE objects detected.")

st.caption("Developed using Python, Streamlit and YOLOv8.")
