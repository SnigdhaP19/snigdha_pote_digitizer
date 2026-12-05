import csv
import io
import math
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

st.set_page_config(page_title="NE 111 Plot Digitizer", layout="wide")
st.title("NE 111 Plot Digitizer")

# Distinct color palette for datasets
DATASET_COLORS = [
    "#e6194B",  # Red
    "#3cb44b",  # Green
    "#4363d8",  # Blue
    "#f58231",  # Orange
    "#911eb4",  # Purple
    "#42d4f4",  # Cyan
    "#f032e6",  # Magenta
    "#bfef45",  # Lime
    "#fabed4",  # Pink
    "#469990",  # Teal
]

# --- Initialize Session State ---
if "cal_pixels" not in st.session_state:
    # List of 3 tuples: [(x0_px, y0_px), (x1_px, y1_px), (y1_px_x, y1_px_y)]
    st.session_state.cal_pixels = []
if "datasets" not in st.session_state:
    # Dict mapping dataset_name -> {"color": hex_str, "points": [{"x": float, "y": float}, ...]}
    st.session_state.datasets = {
        "Dataset 1": {"color": DATASET_COLORS[0], "points": []}
    }
if "active_dataset" not in st.session_state:
    st.session_state.active_dataset = "Dataset 1"
if "last_click" not in st.session_state:
    st.session_state.last_click = None
if "file_signature" not in st.session_state:
    st.session_state.file_signature = None


# --- Coordinate Transformation Math (Handles Rotation + Linear/Log Scales) ---
def compute_calibration_matrices(cal_pixels, x0, x1, y0, y1, x_scale, y_scale):
    """
    Uses 3 clicked pixel points:
      p0 = Origin (x0, y0)
      px = Point on X-axis (x1, y0)
      py = Point on Y-axis (x0, y1)
    Solves p - p0 = alpha * (px - p0) + beta * (py - p0) to handle arbitrary scan rotation/skew.
    """
    if len(cal_pixels) < 3:
        return None
    p0 = np.array(cal_pixels[0], dtype=float)
    px = np.array(cal_pixels[1], dtype=float)
    py = np.array(cal_pixels[2], dtype=float)

    u = px - p0
    v = py - p0
    basis = np.column_stack((u, v))
    if abs(np.linalg.det(basis)) < 1e-8:
        return None

    try:
        if x_scale == "Logarithmic":
            if x0 <= 0 or x1 <= 0:
                return None
            tx0, tx1 = math.log10(x0), math.log10(x1)
        else:
            tx0, tx1 = float(x0), float(x1)

        if y_scale == "Logarithmic":
            if y0 <= 0 or y1 <= 0:
                return None
            ty0, ty1 = math.log10(y0), math.log10(y1)
        else:
            ty0, ty1 = float(y0), float(y1)
    except ValueError:
        return None

    return {
        "p0": p0,
        "basis": basis,
        "tx0": tx0,
        "tx1": tx1,
        "ty0": ty0,
        "ty1": ty1,
        "x_scale": x_scale,
        "y_scale": y_scale,
    }


def pixel_to_data(px_xy, cal_model):
    p = np.array(px_xy, dtype=float)
    alpha, beta = np.linalg.solve(cal_model["basis"], p - cal_model["p0"])
    tx = cal_model["tx0"] + alpha * (cal_model["tx1"] - cal_model["tx0"])
    ty = cal_model["ty0"] + beta * (cal_model["ty1"] - cal_model["ty0"])
    x_val = 10 ** tx if cal_model["x_scale"] == "Logarithmic" else tx
    y_val = 10 ** ty if cal_model["y_scale"] == "Logarithmic" else ty
    return float(x_val), float(y_val)


def data_to_pixel(x_val, y_val, cal_model):
    try:
        if cal_model["x_scale"] == "Logarithmic":
            if x_val <= 0:
                return None
            tx = math.log10(x_val)
        else:
            tx = float(x_val)

        if cal_model["y_scale"] == "Logarithmic":
            if y_val <= 0:
                return None
            ty = math.log10(y_val)
        else:
            ty = float(y_val)
    except (ValueError, TypeError):
        return None

    dx = cal_model["tx1"] - cal_model["tx0"]
    dy = cal_model["ty1"] - cal_model["ty0"]
    if abs(dx) < 1e-12 or abs(dy) < 1e-12:
        return None

    alpha = (tx - cal_model["tx0"]) / dx
    beta = (ty - cal_model["ty0"]) / dy
    p = cal_model["p0"] + cal_model["basis"] @ np.array([alpha, beta])
    return float(p[0]), float(p[1])


def generate_custom_csv(datasets, x_label, y_label):
    """
    Formats CSV strictly per NE 111 spec:
      Row 1: Dataset 1 |           | Dataset 2 |           | ...
      Row 2: x-label   | y-label   | x-label   | y-label   | ...
      Row 3+: x0       | y0        | x0        | y0        | ...
    """
    output = io.StringIO()
    writer = csv.writer(output)
    ds_names = list(datasets.keys())

    if not ds_names:
        return ""

    row1 = []
    row2 = []
    for name in ds_names:
        row1.extend([name, ""])
        row2.extend([x_label, y_label])

    writer.writerow(row1)
    writer.writerow(row2)

    max_len = max((len(datasets[name]["points"]) for name in ds_names), default=0)
    for i in range(max_len):
        row = []
        for name in ds_names:
            pts = datasets[name]["points"]
            if i < len(pts):
                row.extend([pts[i]["x"], pts[i]["y"]])
            else:
                row.extend(["", ""])
        writer.writerow(row)

    return output.getvalue()


# --- Sidebar Controls ---
with st.sidebar:
    st.header("1. Upload Graph Image")
    uploaded_file = st.file_uploader(
        "Upload PNG, JPG, GIF, or TIFF",
        type=["png", "jpg", "jpeg", "gif", "tiff", "tif"],
    )

    st.header("2. Axis Labels & Scales")
    x_label = st.text_input("X-Axis Label", value="x-label")
    y_label = st.text_input("Y-Axis Label", value="y-label")

    c1, c2 = st.columns(2)
    with c1:
        x_scale = st.selectbox("X Scale", ["Linear", "Logarithmic"])
    with c2:
        y_scale = st.selectbox("Y Scale", ["Linear", "Logarithmic"])

    st.subheader("Calibration Reference Values")
    st.caption(
        "Click 3 points on the graph: (1) Origin (X0, Y0), (2) Known point on X-axis (X1, Y0), (3) Known point on Y-axis (X0, Y1)."
    )
    c3, c4 = st.columns(2)
    with c3:
        x0_val = st.number_input("Origin X (X0)", value=1.0 if x_scale == "Logarithmic" else 0.0, format="%g")
        x1_val = st.number_input("X-Ref Value (X1)", value=10.0, format="%g")
    with c4:
        y0_val = st.number_input("Origin Y (Y0)", value=1.0 if y_scale == "Logarithmic" else 0.0, format="%g")
        y1_val = st.number_input("Y-Ref Value (Y1)", value=10.0, format="%g")

    if st.button("Reset Calibration Points", use_container_width=True):
        st.session_state.cal_pixels = []
        st.session_state.last_click = None
        st.rerun()

    st.header("3. Datasets")
    # Add a new dataset
    new_ds_col1, new_ds_col2 = st.columns([3, 1])
    with new_ds_col1:
        new_ds_name = st.text_input(
            "New Dataset Name",
            value=f"Dataset {len(st.session_state.datasets) + 1}",
            label_visibility="collapsed",
        )
    with new_ds_col2:
        if st.button("Add", use_container_width=True):
            clean_name = new_ds_name.strip()
            if clean_name and clean_name not in st.session_state.datasets:
                color = DATASET_COLORS[len(st.session_state.datasets) % len(DATASET_COLORS)]
                st.session_state.datasets[clean_name] = {"color": color, "points": []}
                st.session_state.active_dataset = clean_name
                st.rerun()

    ds_list = list(st.session_state.datasets.keys())
    if ds_list:
        if st.session_state.active_dataset not in ds_list:
            st.session_state.active_dataset = ds_list[0]
        active_ds = st.selectbox(
            "Active Dataset",
            ds_list,
            index=ds_list.index(st.session_state.active_dataset),
        )
        st.session_state.active_dataset = active_ds

        # Rename active dataset
        renamed_ds = st.text_input("Rename Selected Dataset", value=active_ds)
        if renamed_ds.strip() and renamed_ds.strip() != active_ds:
            new_key = renamed_ds.strip()
            if new_key not in st.session_state.datasets:
                updated = {}
                for k, v in st.session_state.datasets.items():
                    updated[new_key if k == active_ds else k] = v
                st.session_state.datasets = updated
                st.session_state.active_dataset = new_key
                st.rerun()

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Undo Last Point", use_container_width=True):
                if st.session_state.datasets[st.session_state.active_dataset]["points"]:
                    st.session_state.datasets[st.session_state.active_dataset]["points"].pop()
                    st.rerun()
        with b2:
            if st.button("Delete Dataset", use_container_width=True):
                if len(st.session_state.datasets) > 1:
                    del st.session_state.datasets[st.session_state.active_dataset]
                    st.session_state.active_dataset = list(st.session_state.datasets.keys())[0]
                else:
                    st.session_state.datasets[st.session_state.active_dataset]["points"] = []
                st.rerun()

    st.header("4. Zoom")
    zoom = st.slider("Image Zoom (%)", min_value=50, max_value=250, value=100, step=10)


# --- Main Workspace ---
if uploaded_file is None:
    st.info("Upload a graph image (PNG, JPG, GIF, or TIFF) in the sidebar to begin.")
    st.stop()

# Reset state if a brand-new image file is uploaded
sig = (uploaded_file.name, uploaded_file.size)
if st.session_state.file_signature != sig:
    st.session_state.file_signature = sig
    st.session_state.cal_pixels = []
    st.session_state.last_click = None

# Load image and convert to RGB (supports greyscale, RGBA, palette GIFs, and TIFFs)
raw_img = Image.open(uploaded_file).convert("RGB")
orig_w, orig_h = raw_img.size
scale_factor = zoom / 100.0
disp_w = max(1, int(round(orig_w * scale_factor)))
disp_h = max(1, int(round(orig_h * scale_factor)))

# Build calibration model if 3 points are set
cal_model = compute_calibration_matrices(
    st.session_state.cal_pixels, x0_val, x1_val, y0_val, y1_val, x_scale, y_scale
)

# Choose interaction mode automatically or manually
cal_done = len(st.session_state.cal_pixels) == 3
mode_options = ["Calibrate Axes (3 clicks)", "Digitize Data Points"]
default_mode_idx = 1 if cal_done else 0
mode = st.radio("Interaction Mode", mode_options, index=default_mode_idx, horizontal=True)

if len(st.session_state.cal_pixels) < 3:
    prompts = [
        "Step 1/3: Click the **Origin (X0, Y0)** on the graph.",
        "Step 2/3: Click a known reference point along the **X-axis (X1, Y0)**.",
        "Step 3/3: Click a known reference point along the **Y-axis (X0, Y1)**.",
    ]
    st.warning(prompts[len(st.session_state.cal_pixels)])
elif cal_model is None:
    st.error(
        "Invalid calibration parameters: ensure the 3 calibration points are not collinear and that logarithmic axis values are strictly positive (> 0)."
    )
else:
    st.success(
        f"Axes calibrated! Click points on the graph to add them to **{st.session_state.active_dataset}**."
    )

# Draw overlays on a zoomed copy of the image
canvas_img = raw_img.resize((disp_w, disp_h), Image.Resampling.LANCZOS)
draw = ImageDraw.Draw(canvas_img)

# 1. Draw calibration points and axis vectors
cal_colors = ["#ff0000", "#0066ff", "#00aa00"]
cal_labels = ["Origin", "X-Ref", "Y-Ref"]
scaled_cal = [(px * scale_factor, py * scale_factor) for px, py in st.session_state.cal_pixels]

if len(scaled_cal) >= 2:
    draw.line([scaled_cal[0], scaled_cal[1]], fill="#0066ff", width=2)
if len(scaled_cal) >= 3:
    draw.line([scaled_cal[0], scaled_cal[2]], fill="#00aa00", width=2)

for idx, (sx, sy) in enumerate(scaled_cal):
    r = 6
    draw.ellipse((sx - r, sy - r, sx + r, sy + r), fill=cal_colors[idx], outline="white", width=2)
    draw.text((sx + 8, sy - 8), cal_labels[idx], fill=cal_colors[idx])

# 2. Draw all dataset points (recomputed from data values so table edits update graph!)
if cal_model is not None:
    for ds_name, ds_info in st.session_state.datasets.items():
        color = ds_info["color"]
        for pt in ds_info["points"]:
            px_coords = data_to_pixel(pt["x"], pt["y"], cal_model)
            if px_coords is not None:
                sx = px_coords[0] * scale_factor
                sy = px_coords[1] * scale_factor
                r = 5
                draw.ellipse((sx - r, sy - r, sx + r, sy + r), fill=color, outline="white", width=2)

# Layout: Image Canvas on Left, Live Editable Table & CSV Export on Right
col_canvas, col_data = st.columns([3, 2])

with col_canvas:
    coords = streamlit_image_coordinates(canvas_img, key="digitizer_canvas")

    if coords is not None:
        # Convert clicked display coordinates back to original unzoomed image pixel coordinates
        orig_click = (coords["x"] / scale_factor, coords["y"] / scale_factor)
        if orig_click != st.session_state.last_click:
            st.session_state.last_click = orig_click
            if mode.startswith("Calibrate"):
                if len(st.session_state.cal_pixels) < 3:
                    st.session_state.cal_pixels.append(orig_click)
                    st.rerun()
                else:
                    # Replace calibration starting over if user clicks while in Calibrate mode
                    st.session_state.cal_pixels = [orig_click]
                    st.rerun()
            else:
                if cal_model is not None:
                    dx, dy = pixel_to_data(orig_click, cal_model)
                    st.session_state.datasets[st.session_state.active_dataset]["points"].append(
                        {"x": round(dx, 6), "y": round(dy, 6)}
                    )
                    st.rerun()

with col_data:
    st.subheader(f"Live Data: {st.session_state.active_dataset}")
    st.caption("Edit cells below to update the markers on the graph in real time.")

    active_pts = st.session_state.datasets[st.session_state.active_dataset]["points"]
    df = pd.DataFrame(active_pts, columns=["x", "y"]) if active_pts else pd.DataFrame(columns=["x", "y"])

    edited_df = st.data_editor(
        df,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "x": st.column_config.NumberColumn(x_label, format="%g"),
            "y": st.column_config.NumberColumn(y_label, format="%g"),
        },
        key=f"editor_{st.session_state.active_dataset}",
    )

    # Sync edits from the data table back into session state & update markers immediately
    cleaned_pts = []
    for _, row in edited_df.dropna(subset=["x", "y"]).iterrows():
        cleaned_pts.append({"x": float(row["x"]), "y": float(row["y"])})

    if cleaned_pts != active_pts:
        st.session_state.datasets[st.session_state.active_dataset]["points"] = cleaned_pts
        st.rerun()

    st.divider()
    st.subheader("Export CSV")
    csv_data = generate_custom_csv(st.session_state.datasets, x_label, y_label)
    st.download_button(
        label="Download CSV File",
        data=csv_data,
        file_name="digitized_plot.csv",
        mime="text/csv",
        use_container_width=True,
    )

    with st.expander("Preview Raw CSV Output"):
        st.code(csv_data, language="csv")