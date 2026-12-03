import hashlib
import colorsys
import csv
import io
from html import escape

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
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    datasets = list(datasets.values())

    writer.writerow([cell for dataset in datasets for cell in (dataset["name"], "")])
    writer.writerow([cell for dataset in datasets for cell in (x_label or "X", y_label or "Y")])

    converted = [
        [pixel_to_data(point, calibration, *settings) for point in dataset["points"]]
        for dataset in datasets
    ]
    for i in range(max((len(rows) for rows in converted), default=0)):
        row = []
        for rows in converted:
            row.extend(rows[i] if i < len(rows) else ("", ""))
        writer.writerow(row)

    return output.getvalue()



def dataset_color(index):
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



def inject_styles():
    st.markdown(
        """
        <style>
        :root {
            --pd-bg: #000000;
            --pd-surface: #111417;
            --pd-edge: #414B54;
            --pd-text: #F3F6F8;
            --pd-muted: #B9C5CE;
            --pd-accent: #69E4D2;
            --pd-display: "Bahnschrift", "Trebuchet MS", "Segoe UI", sans-serif;
            --pd-mono: "Cascadia Mono", "Consolas", "DejaVu Sans Mono", monospace;
        }
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            background: #000 !important;
            color: var(--pd-text);
        }
        [data-testid="stHeader"] { background: #000 !important; }
        .block-container { max-width: 1460px; padding-top: 2.7rem; padding-bottom: 3rem; }
        .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
            font-family: var(--pd-display);
            color: var(--pd-text); letter-spacing: -0.025em;
        }
        .stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p {
            color: var(--pd-muted) !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"],
        [data-testid="stForm"], [data-testid="stExpander"] details {
            border-radius: 4px !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"]:has(> div[data-testid="stVerticalBlock"]) {
            border-color: var(--pd-edge);
        }
        [data-testid="stTextInput"] [data-baseweb="input"],
        [data-testid="stNumberInput"] [data-baseweb="input"],
        [data-testid="stSelectbox"] [data-baseweb="select"] > div,
        [data-testid="stFileUploaderDropzone"] {
            background-color: #161B20 !important;
            border: 1px solid #46525D !important;
            border-radius: 3px !important;
            color: var(--pd-text) !important;
        }
        [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input {
            color: var(--pd-text) !important;
            caret-color: var(--pd-accent);
        }
        [data-testid="stTextInput"] input::placeholder { color: #AAB6C1 !important; }
        [data-testid="stFileUploaderDropzone"] small { color: var(--pd-muted) !important; }
        [data-testid="stDataFrame"] { border-radius: 3px !important; }
        [data-testid="stMetric"] {
            background: var(--pd-surface); border: 1px solid var(--pd-edge);
            border-top: 2px solid var(--pd-accent); border-radius: 3px;
            padding: .65rem .8rem; min-width: 0;
        }
        [data-testid="stMetricLabel"] p {
            color: var(--pd-muted) !important; font-family: var(--pd-mono);
            font-size: .76rem; letter-spacing: .02em;
        }
        [data-testid="stMetricValue"] { font-family: var(--pd-display); color: var(--pd-text); }
        .stButton button, .stDownloadButton button, .stFormSubmitButton button,
        [data-testid="stFileUploaderDropzone"] button {
            border-radius: 3px !important; font-weight: 600;
        }
        .stButton button:not(:disabled), .stFormSubmitButton button:not(:disabled),
        [data-testid="stFileUploaderDropzone"] button:not(:disabled) {
            background: #1B2228 !important; border: 1px solid #52616C !important;
            color: var(--pd-text) !important;
        }
        .stButton button:not(:disabled):hover, .stFormSubmitButton button:not(:disabled):hover {
            border-color: var(--pd-accent) !important; color: var(--pd-accent) !important;
        }
        .stDownloadButton button {
            background: var(--pd-accent) !important; border: 1px solid var(--pd-accent) !important;
            color: #071615 !important;
        }
        .stDownloadButton button p { color: #071615 !important; }
        .stDownloadButton button:hover { background: #A0F5E9 !important; }
        .stApp button:focus-visible, .stApp input:focus-visible {
            outline: 2px solid var(--pd-accent) !important; outline-offset: 2px;
        }
        .pd-hero {
            border-top: 3px solid var(--pd-accent);
            border-bottom: 1px solid var(--pd-edge);
            padding: 1.1rem 0 1.2rem; margin-bottom: .85rem;
        }
        .pd-kicker {
            color: var(--pd-accent); font: 600 .78rem var(--pd-mono);
            letter-spacing: .14em; text-transform: uppercase;
        }
        .pd-hero h1 { font-size: clamp(2.1rem, 4vw, 3.4rem); line-height: 1.1; margin: .35rem 0; padding: 0; }
        .pd-hero p { color: var(--pd-muted); margin: .4rem 0 .8rem; max-width: 760px; }
        .pd-steps { display: flex; gap: .45rem 1rem; flex-wrap: wrap; color: var(--pd-muted); font: .78rem var(--pd-mono); }
        .pd-steps b { color: var(--pd-accent); font-weight: 600; }
        .pd-section { border-left: 3px solid var(--pd-accent); padding-left: .65rem; margin: .3rem 0 .1rem; }
        .pd-section h2 { font-size: 1.22rem; margin: 0; padding: 0; line-height: 1.35; }
        .pd-index { color: var(--pd-accent); font: 600 .8rem var(--pd-mono); margin-right: .5rem; }
        .pd-card { background: var(--pd-surface); border: 1px solid var(--pd-edge); border-radius: 3px; padding: .8rem 1rem; }
        .pd-card strong { color: var(--pd-text); }
        .pd-muted { color: var(--pd-muted); overflow-wrap: anywhere; font-size: .88rem; }
        .pd-state { background: var(--pd-surface); border: 1px solid var(--pd-edge); border-top: 2px solid var(--pd-accent); padding: .65rem .8rem; border-radius: 3px; }
        .pd-state small { color: var(--pd-muted); font-family: var(--pd-mono); }
        .pd-state strong { display: block; color: var(--pd-text); font-family: var(--pd-display); font-size: 1.1rem; margin-top: .3rem; }
        .pd-series { display: flex; align-items: center; gap: .55rem; padding: .4rem 0; border-bottom: 1px solid #303840; color: var(--pd-text); overflow-wrap: anywhere; }
        .pd-swatch { display: inline-block; width: 13px; height: 13px; border: 1px solid #E6EBEF; flex-shrink: 0; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def section_heading(index, title, subtitle=None):
    st.markdown(
        f'<div class="pd-section"><h2><span class="pd-index">{index}</span>{title}</h2></div>',
        unsafe_allow_html=True,
    )
    if subtitle:
        st.caption(subtitle)


def nice_status(calibration_count, valid):
    if calibration_count < 3:
        return "Waiting for calibration"
    if valid:
        return "Ready to digitize"
    return "Fix calibration"


st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide")
inject_styles()

# These values survive Streamlit reruns.
defaults = {
    "calibration": [], "last_click": None, "image_id": None,
    "datasets": {}, "next_dataset": 0, "graph_revision": 0,
    "viewport_signature": None, "viewport_revision": 0
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

st.markdown(
    """
    <div class="pd-hero">
        <div class="pd-kicker">NE111 / Data extraction workspace</div>
        <h1>Plot Digitizer<span style="color:#69E4D2">.</span></h1>
        <p>Extract numerical data from graphs with precise calibration, point-by-point tracing and editable datasets.</p>
        <div class="pd-steps">
            <span><b>01</b> Upload</span><span><b>02</b> Calibrate</span>
            <span><b>03</b> Trace</span><span><b>04</b> Review</span><span><b>05</b> Export</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

section_heading("01", "Upload a graph", "PNG, JPG, GIF, TIFF and greyscale images are supported.")
uploaded_file = st.file_uploader(
    "Graph image",
    type=["png", "jpg", "jpeg", "gif", "tiff", "tif"],
    label_visibility="collapsed",
    help="For GIF and TIFF files, the first frame or page is used."
)

if uploaded_file is None:
    st.markdown(
        """
        <div class="pd-card">
            <strong>Start with a graph image.</strong>
            <p class="pd-muted">Choose a plot with readable numeric axes. Enter the reference values, select three reference points, then trace and export your datasets.</p>
            <div class="pd-steps"><span>LINEAR / LOG / SEMI-LOG</span><span>ROTATION SUPPORT</span><span>LIVE EDITING</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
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

calibration = st.session_state.calibration
n = len(calibration)
valid = False

overview_cols = st.columns([1.15, 1, 1, 1], gap="small")
with overview_cols[0]:
    st.markdown(
        f"""
        <div class="pd-card">
            <strong>Loaded image</strong><br>
            <span class="pd-muted">{escape(uploaded_file.name)} · {image.width:,} × {image.height:,} px</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with overview_cols[1]:
    st.metric("Reference points", f"{n}/3")
with overview_cols[2]:
    st.metric("Datasets", len(st.session_state.datasets))
with overview_cols[3]:
    status_slot = st.empty()

controls_col, graph_col = st.columns([1.05, 2.35], gap="large")
with controls_col:
    calibration_panel = st.container(border=True)
    dataset_controls = st.container(border=True) if n == 3 else st.container()
with graph_col:
    graph_container = st.container(border=True)

with calibration_panel:
    section_heading("02", "Calibrate axes", "Click the axis origin, then the X reference, then the Y reference.")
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

    st.button(
        "Reset calibration and clear points",
        on_click=reset_calibration,
        help="Removes all calibration markers and digitized points, but keeps dataset names."
    )

    settings = (x0, x1, y0, y1, x_scale, y_scale)
    if n < 3:
        st.progress(n / 3, text=f"{n} of 3 reference points selected")
        st.info([
            "Click the axes intersection (origin).",
            "Click the X reference on the same horizontal graph axis.",
            "Click the Y reference on the same vertical graph axis."
        ][n])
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
            st.success("Calibration complete! You can now digitize points.")
            st.caption("Black markers are the three calibration reference points.")

status_slot.markdown(
    f'<div class="pd-state"><small>STATUS</small><strong>{nice_status(n, valid)}</strong></div>',
    unsafe_allow_html=True,
)

with dataset_controls:
    if n == 3:
        section_heading("03", "Datasets", "Create, rename, recolour and manage multiple digitized lines.")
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
            "Dataset colour",
            value=dataset["color"],
            key=f"color_{image_id}_{active}",
            help="Changes all existing and future markers for the active dataset."
        )

        action_a, action_b = st.columns(2)
        action_a.button("Undo last point", on_click=undo_point, args=(active,),
                        disabled=not dataset["points"])
        action_b.button("Delete active dataset", on_click=delete_dataset, args=(active,))

        st.caption("New clicks are added to the active dataset.")
        for item_id, item in st.session_state.datasets.items():
            active_text = " · active" if item_id == active else ""
            st.markdown(
                f"""
                <div class="pd-series">
                    <span class="pd-swatch" style="background:{item['color']};"></span>
                    <span><strong>{escape(item['name'])}</strong> — {len(item['points'])} points{active_text}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

# Draw display image with markers.
display_image = image.copy()
draw = ImageDraw.Draw(display_image)
radius = max(3, int(image.width * 0.006))
for dataset in st.session_state.datasets.values():
    for point in dataset["points"]:
        draw_marker(draw, point, dataset["color"], radius)
for point in calibration:
    draw_marker(draw, point, "black", radius)

phase = "calibrate" if n < 3 else "digitize"
with graph_container:
    section_heading("XY", "Graph workspace", "Zoom, pan and click directly on the graph.")
    if n < 3:
        st.info([
            "1 / 3 — Click the origin (axes intersection).",
            "2 / 3 — Click the X-axis reference.",
            "3 / 3 — Click the Y-axis reference."
        ][n])
    elif valid:
        st.info("Click directly on the graph to add points to the active dataset.")
    else:
        st.warning("Correct the calibration error before adding data points.")

    zoom = st.slider("Image zoom", 1, 4, 1, key=f"zoom_{image_id}",
                     help="Zoom in to select points more precisely.")
    pan_x = pan_y = 50
    if zoom > 1:
        pan_col1, pan_col2 = st.columns(2)
        pan_x = pan_col1.slider("Horizontal position", 0, 100, 50, key=f"pan_x_{image_id}")
        pan_y = pan_col2.slider("Vertical position", 0, 100, 50, key=f"pan_y_{image_id}",
                                help="0 = bottom, 100 = top.")
        st.caption("Use the sliders to move around the zoomed image.")

    box = zoom_box(image.width, image.height, zoom, pan_x, pan_y)
    viewport = display_image.crop(box)
    if zoom > 1:
        target_width = min(1200, max(600, image.width))
        target_height = max(1, round(viewport.height * target_width / viewport.width))
        if target_height > 1800:
            target_width = max(1, round(target_width * 1800 / target_height))
            target_height = 1800
        viewport = viewport.resize((target_width, target_height), Image.Resampling.LANCZOS)

    signature = (image_id, st.session_state.graph_revision, phase, box, viewport.size)
    if signature != st.session_state.viewport_signature:
        st.session_state.viewport_signature = signature
        st.session_state.viewport_revision += 1
    graph_key = f"graph_{image_id}_{st.session_state.viewport_revision}"
    coordinates = streamlit_image_coordinates(
        viewport,
        key=graph_key,
        use_column_width="always",
        cursor="crosshair"
    )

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
    if calibration:
        for label, point in zip(["Origin", "X reference", "Y reference"], calibration):
            st.write(f"{label}: ({point[0]:.1f}, {point[1]:.1f})")
    else:
        st.caption("No calibration points selected yet.")

if n == 3:
    st.divider()
    section_heading("04", "Review your datasets", "Edit a coordinate in the table to move its marker on the graph.")
    total_points = sum(len(d["points"]) for d in st.session_state.datasets.values())
    metric_a, metric_b = st.columns(2)
    metric_a.metric("Datasets", len(st.session_state.datasets))
    metric_b.metric("Recorded points", total_points)

    for dataset_id, dataset in st.session_state.datasets.items():
        st.markdown(f"#### {dataset['name']}")
        if not dataset["points"]:
            st.caption("No points yet. Select this dataset and click the graph.")
        if valid and dataset["points"]:
            rows = []
            for point in dataset["points"]:
                x, y = pixel_to_data(point, calibration, *settings)
                rows.append({"X": x, "Y": y})
            fingerprint = hashlib.sha256(
                repr((dataset["points"], calibration, settings, x_label, y_label)).encode()
            ).hexdigest()
            editor_key = f"editor_{image_id}_{dataset_id}_{fingerprint}"
            edited = st.data_editor(
                rows,
                key=editor_key,
                hide_index=True,
                num_rows="fixed",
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
    section_heading("05", "Export your data", "Dataset names are written in the first row and axis labels in the second row.")
    if not valid:
        st.info("Complete a valid calibration before exporting.")
    elif not total_points:
        st.info("Add at least one data point to enable CSV export.")
    else:
        csv_data = build_csv(st.session_state.datasets, calibration, settings, x_label, y_label)
        st.download_button(
            label="Download CSV",
            type="primary",
            data=csv_data.encode("utf-8-sig"),
            file_name="digitized_data.csv",
            mime="text/csv"
        )
