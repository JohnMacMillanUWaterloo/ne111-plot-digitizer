from streamlit_image_coordinates import streamlit_image_coordinates
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Plot Digitizer",
    page_icon="📈",
    layout="wide"
)

st.title("Plot Digitizer")
st.write("Extract numerical data from images of graphs.")

# Image uploading
st.header("1. Upload your graph")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg", "gif", "tiff", "tif"]
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")

        st.success("Image uploaded successfully!")

        coordinates = streamlit_image_coordinates(
            image,
            key="graph"
        )

        if coordinates is not None:
            st.write("Pixel X:", coordinates["x"])
            st.write("Pixel Y:", coordinates["y"])
        
        st.caption(
            f"Image dimensions: {image.width} × {image.height} pixels"
        )

    except Exception:
        st.error("Unable to open this image. Please try another file.")
