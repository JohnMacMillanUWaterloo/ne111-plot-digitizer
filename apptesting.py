import hashlib
import colorsys
import csv
import io

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, ImageDraw
from streamlit_image_coordinates import streamlit_image_coordinates


def pixel_to_data(point, calibration, x0, x1, y0, y1,
                  x_scale="Linear", y_scale="Linear"):
    origin, x_ref, y_ref = np.array(calibration, dtype=float)
    A = np.column_stack((x_ref - origin, y_ref - origin))
    u, v = np.linalg.solve(A, np.array(point, dtype=float) - origin)

    if x_scale == "Logarithmic":
        x = 10 ** (np.log10(x0) + u * (np.log10(x1) - np.log10(x0)))
    else:
        x = x0 + u * (x1 - x0)

    if y_scale == "Logarithmic":
        y = 10 ** (np.log10(y0) + v * (np.log10(y1) - np.log10(y0)))
    else:
        y = y0 + v * (y1 - y0)

    return float(x), float(y)



def data_to_pixel(point, calibration, x0, x1, y0, y1,
                  x_scale="Linear", y_scale="Linear"):
    """Inverse of pixel_to_data: map an edited data value onto the image."""
    x, y = map(float, point)
    if not np.all(np.isfinite([x, y])):
        raise ValueError("Coordinates must be finite numbers.")

    def fraction(value, start, end, scale):
        if scale == "Logarithmic":
            if value <= 0:
                raise ValueError("Logarithmic coordinates must be positive.")
            value, start, end = np.log10([value, start, end])
        return (value - start) / (end - start)

    u = fraction(x, x0, x1, x_scale)
    v = fraction(y, y0, y1, y_scale)
    origin, x_ref, y_ref = np.array(calibration, dtype=float)
    pixel = origin + u * (x_ref - origin) + v * (y_ref - origin)
    if not np.all(np.isfinite(pixel)):
        raise ValueError("Coordinates are too large.")
    return tuple(map(float, pixel))


def zoom_box(width, height, zoom, pan_x, pan_y):
    """Crop a movable viewport, keeping all saved points in original pixels."""
    crop_w = max(1, round(width / zoom))
    crop_h = max(1, round(height / zoom))
    left = round((width - crop_w) * pan_x / 100)
    top = round((height - crop_h) * (100 - pan_y) / 100)
    return left, top, left + crop_w, top + crop_h


def viewport_to_pixel(click, box, rendered_size):
    left, top, right, bottom = box
    width = click.get("width") or rendered_size[0]
    height = click.get("height") or rendered_size[1]
    return (left + click["x"] * (right - left) / width,
            top + click["y"] * (bottom - top) / height)


def apply_table_edits(original, edited, points, calibration, settings, image_size):
    """Apply only changed rows, atomically; reject invalid edits."""
    updated = list(points)
    if len(original) != len(edited):
        raise ValueError("The number of rows cannot change here.")
    for i, (before, after) in enumerate(zip(original, edited)):
        if before == after:
            continue
        try:
            x, y = float(after["X"]), float(after["Y"])
        except (ValueError, TypeError, KeyError):
            raise ValueError("Enter a number in both columns.") from None
        px, py = data_to_pixel((x, y), calibration, *settings)
        if not (0 <= px < image_size[0] and 0 <= py < image_size[1]):
            raise ValueError("The edited point must be inside the image.")
        updated[i] = (px, py)
    return updated


def build_csv(datasets, calibration, settings, x_label, y_label):
    """Export two columns per dataset, padding shorter datasets with blanks."""
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    datasets = list(datasets.values())

    # First header: dataset name above each pair of columns.
    writer.writerow([cell for dataset in datasets
                     for cell in (dataset["name"], "")])
    # Second header: axis labels, repeated for each dataset.
    writer.writerow([cell for dataset in datasets
                     for cell in (x_label or "X", y_label or "Y")])

    converted = [
        [pixel_to_data(point, calibration, *settings)
         for point in dataset["points"]]
        for dataset in datasets
    ]
    for i in range(max((len(rows) for rows in converted), default=0)):
        row = []
        for rows in converted:
            row.extend(rows[i] if i < len(rows) else ("", ""))
        writer.writerow(row)

    return output.getvalue()


def dataset_color(index):
    # A different hue for each new dataset.
    hue = (0.79 + index * 0.61803398875) % 1
    rgb = colorsys.hsv_to_rgb(hue, 0.85, 0.85)
    return "#" + "".join(f"{round(c * 255):02x}" for c in rgb)


def add_dataset(name):
    index = st.session_state.next_dataset
    st.session_state.datasets[index] = {
        "name": name,
        "color": dataset_color(index),
        "points": []
    }
    st.session_state.next_dataset += 1
    st.session_state.active_dataset = index


def delete_dataset(index):
    del st.session_state.datasets[index]
    if not st.session_state.datasets:
        add_dataset("Dataset 1")
    else:
        st.session_state.active_dataset = next(iter(st.session_state.datasets))


def reset_calibration():
    # Keep dataset names, but discard points from the old calibration.
    st.session_state.calibration = []
    for dataset in st.session_state.datasets.values():
        dataset["points"] = []
    st.session_state.last_click = None
    st.session_state.graph_revision += 1


def undo_point(index):
    points = st.session_state.datasets[index]["points"]
    if points:
        points.pop()


def draw_marker(draw, point, color, radius):
    x, y = point
    draw.ellipse((x-radius, y-radius, x+radius, y+radius),
                 fill=color, outline="white", width=2)


st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide")
st.title("Plot Digitizer")
st.caption("Turn a graph image into numerical data — calibrate, trace, review and export.")

# These values survive Streamlit reruns.
defaults = {
    "calibration": [], "last_click": None, "image_id": None,
    "datasets": {}, "next_dataset": 0, "graph_revision": 0,
    "viewport_signature": None, "viewport_revision": 0
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

st.subheader("1 · Upload a graph")
uploaded_file = st.file_uploader(
    "Graph image (PNG, JPG, GIF or TIFF)",
    type=["png", "jpg", "jpeg", "gif", "tiff", "tif"],
    help="Colour and greyscale images are supported. For GIF and TIFF, the first frame or page is used."
)
if uploaded_file is None:
    st.info("Upload a graph with readable numerical X and Y axes to get started.")
    with st.container(border=True):
        st.markdown("**How it works**")
        st.write("1. Set the axis values and click three reference points.")
        st.write("2. Name your datasets and click the points you want to extract.")
        st.write("3. Review or edit the coordinates, then download the CSV.")
        st.caption("Linear, logarithmic and slightly rotated plots are supported.")
    st.stop()

image_id = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
if image_id != st.session_state.image_id or not st.session_state.datasets:
    st.session_state.image_id = image_id
    st.session_state.calibration = []
    st.session_state.last_click = None
    st.session_state.datasets = {}
    st.session_state.next_dataset = 0
    st.session_state.graph_revision += 1
    add_dataset("Dataset 1")

try:
    image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
except Exception:
    st.error("Unable to open this image. Please try another file.")
    st.stop()

st.caption(f"Loaded image · {image.width:,} × {image.height:,} pixels")
controls_col, graph_col = st.columns([1, 2.4], gap="large")
with controls_col:
    calibration_panel = st.container(border=True)
    dataset_controls = st.container(border=True) if len(st.session_state.calibration) == 3 else st.container()
with graph_col:
    graph_container = st.container(border=True)

with calibration_panel:
    st.subheader("2 · Calibrate axes")
    st.caption("Enter values at the reference points. The origin is the axes intersection, not necessarily (0, 0).")
    col1, col2 = st.columns(2)
    with col1:
        x_label = st.text_input("X-axis label", "X")
        x0 = st.number_input("Origin X value", value=0.0)
        x1 = st.number_input("X reference value", value=10.0)
        x_scale = st.selectbox("X-axis scale", ["Linear", "Logarithmic"])
    with col2:
        y_label = st.text_input("Y-axis label", "Y")
        y0 = st.number_input("Origin Y value", value=0.0)
        y1 = st.number_input("Y reference value", value=10.0)
        y_scale = st.selectbox("Y-axis scale", ["Linear", "Logarithmic"])

    st.button("Reset calibration and clear points", on_click=reset_calibration,
              help="Removes all calibration markers and digitized points, but keeps dataset names.")
    calibration = st.session_state.calibration
    n = len(calibration)
    valid = False
    settings = (x0, x1, y0, y1, x_scale, y_scale)
    if n < 3:
        st.progress(n / 3, text=f"{n} of 3 reference points selected")
        st.info(["Click the axes intersection (origin).",
                 "Click the X reference on the same horizontal graph axis.",
                 "Click the Y reference on the same vertical graph axis."][n])
    else:
        origin, x_ref, y_ref = np.array(calibration, dtype=float)
        A = np.column_stack((x_ref-origin, y_ref-origin))
        if not np.all(np.isfinite([x0, x1, y0, y1])):
            st.error("Reference values must be finite.")
        elif x0 == x1 or y0 == y1:
            st.error("Reference values must be different.")
        elif ((x_scale == "Logarithmic" and min(x0, x1) <= 0) or
              (y_scale == "Logarithmic" and min(y0, y1) <= 0)):
            st.error("Logarithmic axis values must be positive.")
        elif np.linalg.matrix_rank(A) != 2 or np.linalg.cond(A) > 1e6:
            st.error("Invalid calibration. Reset and choose three non-collinear points.")
        else:
            valid = True
            st.success("Calibration complete! Select a dataset below.")


with dataset_controls:
    if n == 3:
        st.subheader("3 · Datasets")
        with st.form("add_dataset_form", clear_on_submit=True):
            name = st.text_input("New dataset name")
            submitted = st.form_submit_button("Add dataset")
        if submitted:
            name = name.strip() or f"Dataset {st.session_state.next_dataset + 1}"
            add_dataset(name)

        active = st.selectbox(
            "Active dataset", list(st.session_state.datasets),
            format_func=lambda i: st.session_state.datasets[i]["name"],
            key="active_dataset"
        )
        dataset = st.session_state.datasets[active]
        rename = st.text_input("Rename active dataset", value=dataset["name"],
                               key=f"rename_{image_id}_{active}")
        if rename.strip():
            dataset["name"] = rename.strip()
        dataset["color"] = st.color_picker(
            "Dataset colour", value=dataset["color"],
            key=f"color_{image_id}_{active}",
            help="Changes all existing and future markers for the active dataset."
        )
        c1, c2 = st.columns(2)
        c1.button("Undo last point", on_click=undo_point, args=(active,),
                  disabled=not dataset["points"])
        c2.button("Delete active dataset", on_click=delete_dataset, args=(active,))
        st.caption("Active dataset is the destination for new clicks.")
        for item_id, item in st.session_state.datasets.items():
            swatch, detail = st.columns([1, 8], gap="small")
            swatch.markdown(
                f'<span style="color:{item["color"]};font-size:1.4em">●</span>',
                unsafe_allow_html=True
            )
            suffix = " · active" if item_id == active else ""
            detail.write(f"{item['name']} — {len(item['points'])} points{suffix}")

# Draw calibration marks and every saved data point.
display_image = image.copy()
draw = ImageDraw.Draw(display_image)
radius = max(3, int(image.width * 0.006))
for dataset in st.session_state.datasets.values():
    for point in dataset["points"]:
        draw_marker(draw, point, dataset["color"], radius)
# Draw reference points last so they stay visible above dataset markers.
for point in calibration:
    draw_marker(draw, point, "black", radius)

# Zoom affects only the viewport, not the saved original-image coordinates.
phase = "calibrate" if n < 3 else "digitize"
with graph_container:
    st.subheader("Graph workspace")
    if n < 3:
        st.caption("Black reference markers: origin · X reference · Y reference")
        st.info(["1 / 3 — Click the origin (axes intersection).",
                 "2 / 3 — Click the X-axis reference.",
                 "3 / 3 — Click the Y-axis reference."][n])
    if n == 3 and valid:
        st.info("Click directly on the graph to add points to the active dataset.")
        st.caption("Black markers indicate calibration reference points.")
    elif n == 3:
        st.warning("Correct the calibration error above before adding data points.")

    zoom = st.slider("Image zoom", 1, 4, 1, key=f"zoom_{image_id}",
                     help="Zoom in to select points more precisely.")
    pan_x = pan_y = 50
    if zoom > 1:
        pan_col1, pan_col2 = st.columns(2)
        pan_x = pan_col1.slider("Horizontal position", 0, 100, 50,
                               key=f"pan_x_{image_id}")
        pan_y = pan_col2.slider("Vertical position", 0, 100, 50,
                               key=f"pan_y_{image_id}",
                               help="0 = bottom, 100 = top.")
        st.caption("Move the sliders to pan. Set zoom to 1 to see the full graph.")

    box = zoom_box(image.width, image.height, zoom, pan_x, pan_y)
    viewport = display_image.crop(box)
    if zoom > 1:
        # Enlarge the cropped region, even for small source images.
        target_width = min(1200, max(600, image.width))
        target_height = max(1, round(viewport.height * target_width / viewport.width))
        if target_height > 1800:
            target_width = max(1, round(target_width * 1800 / target_height))
            target_height = 1800
        viewport = viewport.resize((target_width, target_height), Image.Resampling.LANCZOS)

    # Use a new component key whenever the view or phase changes, including
    # when returning to an earlier zoom. This prevents replay of old clicks.
    signature = (image_id, st.session_state.graph_revision, phase, box, viewport.size)
    if signature != st.session_state.viewport_signature:
        st.session_state.viewport_signature = signature
        st.session_state.viewport_revision += 1
    graph_key = f"graph_{image_id}_{st.session_state.viewport_revision}"
    # Fit the entire viewport inside the graph column without clipping.
    # The component reports the displayed dimensions with every click,
    # so viewport_to_pixel still maps back to original image coordinates.
    coordinates = streamlit_image_coordinates(
        viewport,
        key=graph_key,
        use_column_width="always",
        cursor="crosshair"
    )

# The component retains its previous click on reruns. Process each event once.
if coordinates is not None and (graph_key, coordinates) != st.session_state.last_click:
    st.session_state.last_click = (graph_key, coordinates.copy())
    point = viewport_to_pixel(coordinates, box, viewport.size)
    if 0 <= point[0] < image.width and 0 <= point[1] < image.height:
        if n < 3:
            calibration.append(point)
            st.rerun()
        elif valid:
            st.session_state.datasets[active]["points"].append(point)
            st.rerun()

with graph_col.expander("Calibration pixel coordinates"):
    for label, point in zip(["Origin", "X reference", "Y reference"], calibration):
        st.write(f"{label}: ({point[0]:.1f}, {point[1]:.1f})")

if n == 3:
    st.divider()
    st.subheader("4 · Review your datasets")
    m1, m2 = st.columns(2)
    m1.metric("Datasets", len(st.session_state.datasets))
    m2.metric("Recorded points", sum(len(d["points"]) for d in st.session_state.datasets.values()))
    st.caption("Edit a coordinate in the table to move its marker on the graph. Press Enter to confirm an edit.")
    for dataset_id, dataset in st.session_state.datasets.items():
        st.write(f"{dataset['name']} — {len(dataset['points'])} points")
        if not dataset["points"]:
            st.caption("No points yet. Select this dataset and click the graph.")
        if valid and dataset["points"]:
            rows = []
            for point in dataset["points"]:
                x, y = pixel_to_data(point, calibration, *settings)
                rows.append({"X": x, "Y": y})
            # Reset pending edits when points, calibration or labels change.
            # Internal column names remain distinct even if labels match.
            fingerprint = hashlib.sha256(repr((dataset["points"], calibration,
                                               settings, x_label, y_label)).encode()).hexdigest()
            editor_key = f"editor_{image_id}_{dataset_id}_{fingerprint}"
            edited = st.data_editor(
                rows, key=editor_key, hide_index=True, num_rows="fixed",
                column_config={
                    "X": st.column_config.NumberColumn(x_label or "X", required=True),
                    "Y": st.column_config.NumberColumn(y_label or "Y", required=True)
                }
            )
            if edited != rows:
                try:
                    updated = apply_table_edits(rows, edited, dataset["points"],
                                                calibration, settings, image.size)
                except ValueError as error:
                    st.warning(f"Edit not applied: {error} Correct the table to continue.")
                else:
                    if updated != dataset["points"]:
                        dataset["points"] = updated
                        st.rerun()

    st.divider()
    st.subheader("5 · Export your data")
    st.caption("The CSV contains one X/Y column pair per dataset, with dataset names and axis labels in the first two rows.")
    total_points = sum(len(dataset["points"])
                       for dataset in st.session_state.datasets.values())
    if not valid:
        st.info("Complete a valid calibration before exporting.")
    elif not total_points:
        st.info("Add at least one data point to enable CSV export.")
    else:
        csv_data = build_csv(st.session_state.datasets, calibration, settings,
                             x_label, y_label)
        st.download_button(
            label="Download CSV",
            type="primary",
            data=csv_data.encode("utf-8-sig"),
            file_name="digitized_data.csv",
            mime="text/csv"
        )
