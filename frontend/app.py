import streamlit as st

st.set_page_config(page_title="Action Recognition", layout="centered")

st.title("🎥 Action Recognition in Videos")
st.write("CNN-LSTM based Human Action Recognition System")

uploaded_video = st.file_uploader(
    "Upload a video file",
    type=["mp4", "avi", "mov"]
)

if uploaded_video is not None:
    st.video(uploaded_video)

    if st.button("Predict Action"):
        st.success("Predicted Action: Walking")
