import io
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import streamlit as st

COLORS = [
    "#E63946",  # red
    "#1D3557",  # navy
    "#2A9D8F",  # teal
    "#E9C46A",  # gold
    "#9B5DE5",  # purple
    "#F77F00",  # orange
]


def load_image_rgb(path_or_bytes) -> np.ndarray:
    """Load a color or grayscale image (path or bytes) as an HxWx3 RGB array."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        img = Image.open(io.BytesIO(path_or_bytes))
    else:
        img = Image.open(path_or_bytes)
    return np.asarray(img.convert("RGB"))


def line_intersection(p1, p2, p3, p4) -> np.ndarray:
    """Intersection of line (p1 -> p2) and line (p3 -> p4) in 2D pixel space."""
    p1, p2, p3, p4 = map(lambda v: np.asarray(v, dtype=float), (p1, p2, p3, p4))
    d1 = p2 - p1
    d2 = p4 - p3
    A = np.column_stack([d1, -d2])
    if abs(np.linalg.det(A)) < 1e-9:
        raise ValueError("X-axis and Y-axis lines appear nearly parallel; re-select calibration points.")
    s, _ = np.linalg.solve(A, p3 - p1)
    return p1 + s * d1


def value_from_fraction(t: float, v1: float, v2: float, scale: str = "linear") -> float:
    """Map parameter t (t=0 at ref1, t=1 at ref2) to data value under linear or log10 scale."""
    scale = scale.lower()
    if scale == "linear":
        return float(v1 + t * (v2 - v1))
    elif scale in ("log", "log10"):
        if v1 <= 0 or v2 <= 0:
            raise ValueError("Logarithmic axis values must be positive (greater than 0).")
        log_v1, log_v2 = np.log10(v1), np.log10(v2)
        return float(10.0 ** (log_v1 + t * (log_v2 - log_v1)))
    else:
        raise ValueError(f"Unsupported scale '{scale}'. Use 'linear' or 'log'.")


class PlotCalibrator:
    """
    Calibrates a (possibly rotated) plot from 4 reference points:
    - x1_px, x2_px: two points along the X-axis with known values x1_val, x2_val
    - y1_px, y2_px: two points along the Y-axis with known values y1_val, y2_val
    """

    def __init__(
        self,
        x1_px, x2_px, x1_val: float, x2_val: float,
        y1_px, y2_px, y1_val: float, y2_val: float,
        x_scale: str = "linear",
        y_scale: str = "linear",
    ):
        self.x1_px = np.asarray(x1_px, dtype=float)
        self.x2_px = np.asarray(x2_px, dtype=float)
        self.y1_px = np.asarray(y1_px, dtype=float)
        self.y2_px = np.asarray(y2_px, dtype=float)

        self.x1_val = float(x1_val)
        self.x2_val = float(x2_val)
        self.y1_val = float(y1_val)
        self.y2_val = float(y2_val)

        self.x_scale = x_scale
        self.y_scale = y_scale

        self.origin_px = line_intersection(self.x1_px, self.x2_px, self.y1_px, self.y2_px)
        self.ux = self.x2_px - self.x1_px
        self.uy = self.y2_px - self.y1_px
        self._M = np.column_stack([self.ux, self.uy])
        if abs(np.linalg.det(self._M)) < 1e-9:
            raise ValueError("Calibration axis vectors are collinear.")

        self.sx_ref1 = self._alpha_for_point(self.x1_px)
        self.sx_ref2 = self._alpha_for_point(self.x2_px)
        self.sy_ref1 = self._beta_for_point(self.y1_px)
        self.sy_ref2 = self._beta_for_point(self.y2_px)

    def _solve_ab(self, pt_px) -> tuple[float, float]:
        pt = np.asarray(pt_px, dtype=float)
        alpha, beta = np.linalg.solve(self._M, pt - self.origin_px)
        return float(alpha), float(beta)

    def _alpha_for_point(self, pt_px) -> float:
        return self._solve_ab(pt_px)[0]

    def _beta_for_point(self, pt_px) -> float:
        return self._solve_ab(pt_px)[1]

    def px_to_data(self, px: float, py: float) -> tuple[float, float]:
        alpha, beta = self._solve_ab((px, py))

        denom_x = self.sx_ref2 - self.sx_ref1
        denom_y = self.sy_ref2 - self.sy_ref1
        if abs(denom_x) < 1e-12 or abs(denom_y) < 1e-12:
            raise ValueError("Reference points on an axis coincide.")

        tx = (alpha - self.sx_ref1) / denom_x
        ty = (beta - self.sy_ref1) / denom_y
        return (
            value_from_fraction(tx, self.x1_val, self.x2_val, self.x_scale),
            value_from_fraction(ty, self.y1_val, self.y2_val, self.y_scale),
        )


class NotebookPlotDigitizer:
    def __init__(self, image_rgb: np.ndarray, x_label: str = "x", y_label: str = "y"):
        self.image = image_rgb
        self.x_label = x_label
        self.y_label = y_label

        self.mode = "calibrate"  # "calibrate" -> 4 clicks, then "digitize"
        self.cal_clicks: list[tuple[float, float]] = []
        self.calibrator: PlotCalibrator | None = None

        self.datasets: dict[str, dict] = {}
        self.active_dataset: str | None = None

    def add_dataset(self, name: str):
        if name not in self.datasets:
            color = COLORS[len(self.datasets) % len(COLORS)]
            self.datasets[name] = {"color": color, "pixels": []}
        self.active_dataset = name

    def set_active_dataset(self, name: str):
        if name not in self.datasets:
            raise KeyError(f"Dataset '{name}' does not exist.")
        self.active_dataset = name

    def delete_dataset(self, name: str):
        if name in self.datasets:
            del self.datasets[name]
            if self.active_dataset == name:
                self.active_dataset = next(iter(self.datasets), None)

    def undo_last_point(self):
        if self.mode == "calibrate" and self.cal_clicks:
            self.cal_clicks.pop()
            self.calibrator = None
        elif self.active_dataset and self.datasets[self.active_dataset]["pixels"]:
            self.datasets[self.active_dataset]["pixels"].pop()

    def set_calibration_values(
        self,
        x1_val: float, x2_val: float,
        y1_val: float, y2_val: float,
        x_scale: str = "linear",
        y_scale: str = "linear",
    ):
        if len(self.cal_clicks) != 4:
            raise ValueError(f"Need 4 calibration clicks (X1, X2, Y1, Y2); currently have {len(self.cal_clicks)}.")
        x1_px, x2_px, y1_px, y2_px = self.cal_clicks
        self.calibrator = PlotCalibrator(
            x1_px, x2_px, x1_val, x2_val,
            y1_px, y2_px, y1_val, y2_val,
            x_scale=x_scale, y_scale=y_scale,
        )
        self.mode = "digitize"
        if self.active_dataset is None:
            self.add_dataset("Dataset 1")

    def record_click(self, px: float, py: float):
        if self.mode == "calibrate":
            if len(self.cal_clicks) < 4:
                self.cal_clicks.append((float(px), float(py)))
        elif self.mode == "digitize":
            if self.active_dataset is None:
                self.add_dataset("Dataset 1")
            self.datasets[self.active_dataset]["pixels"].append((float(px), float(py)))

    def get_calibrated_points(self, name: str) -> list[tuple[float, float]]:
        if self.calibrator is None:
            raise RuntimeError("Calibrator not initialized yet.")
        return [self.calibrator.px_to_data(px, py) for (px, py) in self.datasets[name]["pixels"]]

    def to_rubric_csv_string(self) -> str:
        """
        Formats data per spec:
          Row 1: Dataset names (repeating dataset name across its x, y columns)
          Row 2: Axis labels (x-label, y-label repeated per dataset)
          Row 3+: x and y numeric values, padded with empty strings for uneven lengths
        """
        if not self.datasets:
            return ""

        ds_names = list(self.datasets.keys())
        ds_rows = {name: self.get_calibrated_points(name) for name in ds_names}
        max_len = max((len(pts) for pts in ds_rows.values()), default=0)

        row1 = []
        row2 = []
        for name in ds_names:
            row1.extend([name, name])
            row2.extend([self.x_label, self.y_label])

        lines = [
            ",".join(row1),
            ",".join(row2),
        ]

        for r in range(max_len):
            vals = []
            for name in ds_names:
                pts = ds_rows[name]
                if r < len(pts):
                    x_val, y_val = pts[r]
                    vals.extend([f"{x_val:.6g}", f"{y_val:.6g}"])
                else:
                    vals.extend(["", ""])
            lines.append(",".join(vals))

        return "\n".join(lines) + "\n"

    def show(self, figsize=(8, 6)):
        fig, ax = plt.subplots(figsize=figsize)
        cal_labels = ["X1", "X2", "Y1", "Y2"]

        def redraw():
            ax.clear()
            ax.imshow(self.image)
            ax.set_title(f"Mode: {self.mode} | Active: {self.active_dataset}")

            for i, (px, py) in enumerate(self.cal_clicks):
                ax.plot(px, py, "o", markersize=8, markerfacecolor="cyan", markeredgecolor="black")
                ax.text(
                    px + 6, py - 6, cal_labels[i],
                    color="black", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="cyan", alpha=0.85),
                )

            for ds_name, info in self.datasets.items():
                pts = info["pixels"]
                if pts:
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    ax.plot(
                        xs, ys, marker="o", linestyle="-", linewidth=1.2,
                        color=info["color"], label=ds_name,
                    )

            if any(info["pixels"] for info in self.datasets.values()):
                ax.legend(loc="upper right")

            fig.canvas.draw_idle()

        def on_click(event):
            if event.inaxes == ax and event.xdata is not None and event.ydata is not None:
                self.record_click(event.xdata, event.ydata)
                redraw()

        redraw()
        fig.canvas.mpl_connect("button_press_event", on_click)
        plt.tight_layout()
        plt.show()


# Streamlit test output at the bottom
st.text("test")