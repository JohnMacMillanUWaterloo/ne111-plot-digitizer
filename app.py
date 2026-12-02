
import streamlit as st
import numpy as np
import hashlib
from PIL import Image, ImageOps, ImageDraw
from streamlit_image_coordinates import streamlit_image_coordinates


def pixel_to_data(point, calibration, x0, x1, y0, y1,
                  x_scale="Linear", y_scale="Linear"):

    origin, x_ref, y_ref = np.array(calibration, dtype=float)
    point = np.array(point, dtype=float)

    # Construct the calibration matrix
    A = np.column_stack((
        x_ref - origin,
        y_ref - origin
    ))

    # Calculate the relative position along each axis
    u, v = np.linalg.solve(A, point - origin)

    # Convert the X coordinate
    if x_scale == "Logarithmic":
        x = 10 ** (
            np.log10(x0) + u * (np.log10(x1) - np.log10(x0))
        )
    else:
        x = x0 + u * (x1 - x0)

    # Convert the Y coordinate
    if y_scale == "Logarithmic":
        y = 10 ** (
            np.log10(y0) + v * (np.log10(y1) - np.log10(y0))
        )
    else:
        y = y0 + v * (y1 - y0)

    return float(x), float(y)

st.set_page_config(
    page_title="Plot Digitizer",
    page_icon="📈",
    layout="wide"
)

st.title("Plot Digitizer")
st.write("Extract numerical data from images of graphs.")

# Initialize session state
if "calibration" not in st.session_state:
    st.session_state.calibration = []

if "last_click" not in st.session_state:
    st.session_state.last_click = None

if "image_id" not in st.session_state:
    st.session_state.image_id = None

# Upload image
st.header("1. Upload your graph")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg", "gif", "tiff", "tif"]
)

if uploaded_file is not None:

    # Reset calibration when a new image is uploaded
    image_id = hashlib.sha256(uploaded_file.getvalue()).hexdigest()

    if image_id != st.session_state.image_id:
        st.session_state.image_id = image_id
        st.session_state.calibration = []
        st.session_state.last_click = None

    try:
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
    except Exception:
        st.error("Unable to open this image.")
        st.stop()

    st.success("Image uploaded successfully!")

    # Calibration
    st.header("2. Calibrate your axes")

    col1, col2 = st.columns(2)

    with col1:
        x_label = st.text_input("X-axis label", "X")
        x0 = st.number_input("Origin X value", value=0.0)
        x1 = st.number_input("X reference value", value=10.0)

        x_scale = st.selectbox(
            "X-axis scale", ["Linear", "Logarithmic"]
        )

    with col2:
        y_label = st.text_input("Y-axis label", "Y")
        y0 = st.number_input("Origin Y value", value=0.0)
        y1 = st.number_input("Y reference value", value=10.0)

        y_scale = st.selectbox(
            "Y-axis scale", ["Linear", "Logarithmic"]
        )

    # Reset button
    if st.button("Reset calibration"):
        st.session_state.calibration = []

    # Instructions
    instructions = [
        "Click the origin of the axes.",
        "Click a known point on the X-axis.",
        "Click a known point on the Y-axis."
    ]

    n = len(st.session_state.calibration)

    if n < 3:
        st.info(instructions[n])
    else:
        st.success("All three calibration points selected!")

    # Draw calibration markers
    display_image = image.copy()
    draw = ImageDraw.Draw(display_image)

    colors = ["red", "blue", "green"]
    radius = max(3, int(image.width * 0.008))

    for i, (px, py) in enumerate(st.session_state.calibration):
        draw.ellipse(
            (px-radius, py-radius, px+radius, py+radius),
            fill=colors[i],
            outline="white",
            width=1
        )

    # Clickable image
    coordinates = streamlit_image_coordinates(
        display_image,
        key=f"graph_{image_id}"
    )

    # Record new clicks
    if coordinates is not None:
        if coordinates != st.session_state.last_click:

            st.session_state.last_click = coordinates

            if len(st.session_state.calibration) < 3:

                point = (
                    coordinates["x"],
                    coordinates["y"]
                )

                st.session_state.calibration.append(point)
                st.rerun()

    # Display calibration points
    st.write("Calibration points:")

    names = ["Origin", "X reference", "Y reference"]

    for i, point in enumerate(st.session_state.calibration):
        st.write(f"{names[i]}: {point}")

    if len(st.session_state.calibration) == 3:
        st.header("3. Digitize your graph")

        if x0 == x1 or y0 == y1:
            st.error("Reference values must be different.")

        elif (
            (x_scale == "Logarithmic" and min(x0, x1) <= 0)
            or
            (y_scale == "Logarithmic" and min(y0, y1) <= 0)
        ):
            st.error("Logarithmic axis values must be positive.")

        elif coordinates is not None:
            try:
                x, y = pixel_to_data(
                    (coordinates["x"], coordinates["y"]),
                    st.session_state.calibration,
                    x0, x1, y0, y1,
                    x_scale, y_scale
                )

                st.write(f"X coordinate: {x:.4f}")
                st.write(f"Y coordinate: {y:.4f}")

            except np.linalg.LinAlgError:
                st.error("Invalid calibration. Reset and try again.")
