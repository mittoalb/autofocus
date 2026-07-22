"""
Autofocus GUI — 32-ID TXM
=========================

Coordinate-descent 3-motor autofocus that runs standalone (subprocess-
launched by pystream). See README.md for the algorithm.

Motors, in cycle order:
  1. Focal distance (translation along optical axis)
  2. Focus pitch    (rotation, axis outside FOV → image shifts)
  3. Focus yaw      (rotation, axis outside FOV → image shifts)

Focus metric: Laplacian variance of the phase-correlation-registered
overlap region. Higher = sharper. Registration cancels the image shift
introduced by pitch/yaw so the metric only reflects sharpness.
"""

import json
import os
import sys
import time

import numpy as np
from PyQt5 import QtCore, QtWidgets
import pyqtgraph as pg

try:
    import epics
except Exception:  # pragma: no cover
    epics = None

try:
    import pvaccess as pva
except Exception:  # pragma: no cover
    pva = None


SETTINGS_DIR = os.path.expanduser("~/.autofocus")
SETTINGS_FILE = os.path.join(SETTINGS_DIR, "settings.json")


# Pystream-matching dark theme (copied from pystream.py::_apply_dark_theme
# so the autofocus GUI looks consistent when launched from the toolbar).
DARK_STYLESHEET = """
    QMainWindow, QWidget {
        background-color: #1a1a1a;
        color: #e0e0e0;
    }
    QPushButton {
        background-color: #2d2d2d;
        color: #e0e0e0;
        padding: 6px 12px;
        border: 1px solid #404040;
        border-radius: 3px;
    }
    QPushButton:hover {
        background-color: #3a3a3a;
        border: 1px solid #505050;
    }
    QPushButton:pressed {
        background-color: #252525;
    }
    QPushButton:disabled {
        background-color: #202020;
        color: #606060;
        border: 1px solid #303030;
    }
    QPushButton:checked {
        background-color: #1e5a8e;
        border: 1px solid #2980b9;
    }
    QLineEdit, QPlainTextEdit, QTextEdit {
        background-color: #2d2d2d;
        color: #e0e0e0;
        padding: 4px 8px;
        border: 1px solid #404040;
        border-radius: 3px;
    }
    QLabel {
        color: #e0e0e0;
    }
    QGroupBox {
        color: #e0e0e0;
        border: 1px solid #404040;
        border-radius: 5px;
        margin-top: 12px;
        padding-top: 12px;
        font-weight: bold;
    }
    QGroupBox::title {
        subcontrol-origin: margin;
        left: 10px;
        padding: 0 5px;
    }
    QTabWidget::pane {
        border: 1px solid #404040;
        background-color: #1a1a1a;
    }
    QTabBar::tab {
        background-color: #2d2d2d;
        color: #e0e0e0;
        padding: 6px 14px;
        border: 1px solid #404040;
        border-bottom: none;
        border-top-left-radius: 3px;
        border-top-right-radius: 3px;
    }
    QTabBar::tab:selected {
        background-color: #1e5a8e;
        color: #ffffff;
    }
    QTabBar::tab:hover:!selected {
        background-color: #3a3a3a;
    }
    QCheckBox { color: #e0e0e0; spacing: 5px; }
    QCheckBox::indicator {
        width: 16px; height: 16px;
        border: 1px solid #404040; border-radius: 3px;
        background-color: #2d2d2d;
    }
    QCheckBox::indicator:checked {
        background-color: #2980b9;
        border: 1px solid #3a95d8;
    }
    QFormLayout QLabel { color: #e0e0e0; }
    QSplitter::handle { background-color: #2d2d2d; }
"""


DEFAULTS = {
    # Motor PVs — placeholders. Set to real PVs on the PVs tab.
    "focal_pv":     "32id:m5",
    "pitch_pv":     "32id:m6",
    "yaw_pv":       "32id:m7",

    # Detector
    "detector_pv":        "32idbSP1:Pva1:Image",
    "cam_acquire_pv":     "32idbSP1:cam1:Acquire",
    "cam_acquire_rbv_pv": "32idbSP1:cam1:Acquire_RBV",

    # Per-motor coarse step (units match the motor: mm or deg).
    "focal_step_coarse":  0.010,
    "pitch_step_coarse":  0.001,
    "yaw_step_coarse":    0.001,

    # Timing
    "settle_s":            0.5,
    "grab_timeout_s":      5.0,

    # Optimizer
    "coarse_max_steps":    8,
    "fine_multiplier":     0.2,   # fine_step = coarse_step * this
    "fine_max_steps":      6,
    "convergence_frac":    0.02,  # stop if a full cycle improves < 2 %
    "max_cycles":          4,

    # Phase correlation / metric ROI
    "roi_frac":            0.6,   # metric ROI as fraction of overlap
    "min_overlap_frac":    0.35,  # abort sweep if overlap smaller
}


# ── Numpy phase correlation + Laplacian variance ─────────────────────────

def _to_gray_float(img):
    """Return an ndarray as float32 2-D. Collapse a 3rd axis by mean."""
    a = np.asarray(img)
    if a.ndim == 3:
        a = a.mean(axis=-1)
    return a.astype(np.float32, copy=False)


def phase_correlate(ref, cur):
    """Return (dy, dx) shift such that shifting `cur` by (-dy, -dx) aligns
    it with `ref`. Simple full-frame FFT phase correlation; no upsampling.
    Both inputs must be the same shape."""
    r = _to_gray_float(ref)
    c = _to_gray_float(cur)
    # Zero-mean to suppress DC dominance
    r = r - r.mean()
    c = c - c.mean()
    F1 = np.fft.rfft2(r)
    F2 = np.fft.rfft2(c)
    eps = 1e-12
    R = (F1 * np.conj(F2)) / (np.abs(F1 * np.conj(F2)) + eps)
    corr = np.fft.irfft2(R, s=r.shape)
    peak = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dy, dx = peak
    if dy > r.shape[0] // 2:
        dy -= r.shape[0]
    if dx > r.shape[1] // 2:
        dx -= r.shape[1]
    return int(dy), int(dx)


def overlap_roi(shape, dy, dx):
    """Return the (row-slice, col-slice) of `cur` and (row-slice, col-slice)
    of `ref` that together label their common overlap.
    dy, dx are cur's shift RELATIVE to ref (i.e. cur[y] came from ref[y-dy])."""
    h, w = shape
    # Overlap in ref coordinates:
    ry0, ry1 = max(0, dy), min(h, h + dy)
    rx0, rx1 = max(0, dx), min(w, w + dx)
    # Same overlap in cur coordinates:
    cy0, cy1 = max(0, -dy), min(h, h - dy)
    cx0, cx1 = max(0, -dx), min(w, w - dx)
    return (slice(ry0, ry1), slice(rx0, rx1)), (slice(cy0, cy1), slice(cx0, cx1))


_LAPLACIAN_5PT = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)


def _convolve2d_valid(img, kernel):
    """Tiny valid-mode 2-D convolution using pure numpy — avoids scipy."""
    kh, kw = kernel.shape
    ih, iw = img.shape
    oh, ow = ih - kh + 1, iw - kw + 1
    if oh <= 0 or ow <= 0:
        return np.zeros((0, 0), dtype=np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(img, (kh, kw))
    return np.tensordot(windows, kernel, axes=([2, 3], [0, 1]))


def laplacian_variance(img):
    """Variance of the 5-point Laplacian of `img`. Standard sharpness
    metric — higher = more high-frequency content = sharper."""
    a = _to_gray_float(img)
    if a.size == 0 or min(a.shape) < 3:
        return 0.0
    lap = _convolve2d_valid(a, _LAPLACIAN_5PT)
    if lap.size == 0:
        return 0.0
    return float(lap.var())


def metric_on_overlap(ref, cur, roi_frac):
    """Phase-correlate `cur` to `ref`, compute Laplacian variance on the
    central `roi_frac` of their overlap. Returns (metric, dy, dx, overlap_frac)."""
    ref_g = _to_gray_float(ref)
    cur_g = _to_gray_float(cur)
    if ref_g.shape != cur_g.shape:
        return 0.0, 0, 0, 0.0
    dy, dx = phase_correlate(ref_g, cur_g)
    (rs_r, cs_r), (rs_c, cs_c) = overlap_roi(ref_g.shape, dy, dx)
    overlap_h = rs_r.stop - rs_r.start
    overlap_w = cs_r.stop - cs_r.start
    total_h, total_w = ref_g.shape
    overlap_frac = (overlap_h * overlap_w) / max(1, total_h * total_w)
    if overlap_h <= 4 or overlap_w <= 4:
        return 0.0, dy, dx, overlap_frac
    # Central roi_frac of the overlap
    if roi_frac < 1.0:
        rh = max(4, int(overlap_h * roi_frac))
        rw = max(4, int(overlap_w * roi_frac))
        oy = (overlap_h - rh) // 2
        ox = (overlap_w - rw) // 2
        rs_c2 = slice(rs_c.start + oy, rs_c.start + oy + rh)
        cs_c2 = slice(cs_c.start + ox, cs_c.start + ox + rw)
    else:
        rs_c2, cs_c2 = rs_c, cs_c
    metric = laplacian_variance(cur_g[rs_c2, cs_c2])
    return metric, dy, dx, overlap_frac


# ── PVA / EPICS helpers ──────────────────────────────────────────────────

_PVA_CH_CACHE = {}


def _pva_channel(det_pv):
    ch = _PVA_CH_CACHE.get(det_pv)
    if ch is None:
        ch = pva.Channel(det_pv)
        _PVA_CH_CACHE[det_pv] = ch
    return ch


def _ndarray_from_struct(st):
    """Extract a 2-D ndarray from an NTNDArray pva struct."""
    val = st['value'][0]
    flat = None
    for key in ('ushortValue', 'shortValue', 'intValue', 'floatValue',
                'doubleValue', 'ubyteValue', 'byteValue'):
        if key in val:
            flat = np.asarray(val[key])
            break
    if flat is None:
        raise RuntimeError("Unsupported NTNDArray numeric type")
    try:
        dims = st['dimension']
        if len(dims) >= 2:
            h = int(dims[0]['size'])
            w = int(dims[1]['size'])
            if h * w == flat.size:
                return flat.reshape(h, w)
    except Exception:
        pass
    try:
        attrs = st['attribute']
        width, height = None, None
        for attr in attrs:
            name = attr['name']
            if name in ('ArraySize0_Y', 'ArraySizeY', 'dimY'):
                height = int(attr['value'])
            elif name in ('ArraySize1_X', 'ArraySizeX', 'dimX'):
                width = int(attr['value'])
        if width and height and width * height == flat.size:
            return flat.reshape(height, width)
    except Exception:
        pass
    n = flat.size
    for h in range(int(np.sqrt(n)), 0, -1):
        if n % h == 0:
            return flat.reshape(h, n // h)
    side = int(np.sqrt(n))
    return flat.reshape(side, n // side)


def _pva_unique_id(st):
    try:
        d = st.toDict()
        if 'uniqueId' in d:
            return int(d['uniqueId'])
    except Exception:
        pass
    try:
        return int(st['uniqueId'])
    except Exception:
        return None


def grab_image(det_pv, prev_uid=None, min_elapsed=0.0, timeout=5.0):
    """Block until a new frame arrives (or `timeout`), return (ndarray, uid).
    On timeout, returns (None, prev_uid)."""
    if pva is None:
        raise RuntimeError("pvaccess not installed")
    ch = _pva_channel(det_pv)
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            st = ch.get()
            uid = _pva_unique_id(st)
        except Exception:
            time.sleep(0.01)
            continue
        if time.time() - t0 < min_elapsed:
            time.sleep(0.005)
            continue
        if uid is None:
            return _ndarray_from_struct(st), None
        if uid != prev_uid:
            return _ndarray_from_struct(st), uid
        time.sleep(0.01)
    return None, prev_uid


def caget_float(pv, timeout=0.5):
    """Short-timeout caget. 0.5 s keeps the UI responsive when a PV doesn't
    exist — worst case ~1.5 s hang for all 3 motor reads instead of 9 s."""
    if epics is None:
        return None
    try:
        v = epics.caget(pv, timeout=timeout)
        return None if v is None else float(v)
    except Exception:
        return None


def caput_wait(pv, val, timeout=30.0):
    if epics is None:
        raise RuntimeError("pyepics not installed")
    epics.caput(pv, float(val), wait=True, timeout=timeout)


# ── Optimizer worker ─────────────────────────────────────────────────────

class AutofocusWorker(QtCore.QThread):
    """Coordinate-descent autofocus over focal / pitch / yaw."""

    log = QtCore.pyqtSignal(str)
    metric_update = QtCore.pyqtSignal(float, int, int, float)  # metric, dy, dx, overlap_frac
    motor_moved = QtCore.pyqtSignal(str, float)  # motor_key, new_position
    progress = QtCore.pyqtSignal(int, int)  # cycle_idx, total_cycles
    finished_ok = QtCore.pyqtSignal(dict)  # final positions
    failed = QtCore.pyqtSignal(str)

    def __init__(self, config, parent=None):
        super().__init__(parent)
        self.cfg = dict(config)
        self._stop = False
        self._motors = [
            ("focal", self.cfg["focal_pv"], self.cfg["focal_step_coarse"]),
            ("pitch", self.cfg["pitch_pv"], self.cfg["pitch_step_coarse"]),
            ("yaw",   self.cfg["yaw_pv"],   self.cfg["yaw_step_coarse"]),
        ]

    def stop(self):
        self._stop = True

    # ── Frame grab (blocking) ───────────────────────────────────────────
    def _grab(self, min_elapsed):
        img, _ = grab_image(
            self.cfg["detector_pv"],
            prev_uid=None,
            min_elapsed=min_elapsed,
            timeout=float(self.cfg["grab_timeout_s"]),
        )
        return img

    # ── One-motor sweep ─────────────────────────────────────────────────
    def _sweep_one(self, name, pv, coarse_step):
        """Sweep a single motor, coarse then fine, around its current
        position. Returns (best_metric, moved_by).
        The 'reference' frame for phase correlation is a fresh grab at the
        start of THIS sweep — only relevant for pitch/yaw."""
        self.log.emit(f"--- {name}: sweep begin @ step={coarse_step:g} ---")

        p0 = caget_float(pv)
        if p0 is None:
            self.log.emit(f"{name}: cannot read {pv}, skipping")
            return 0.0, 0.0

        ref_img = self._grab(min_elapsed=self.cfg["settle_s"])
        if ref_img is None:
            self.log.emit(f"{name}: no reference frame within timeout, skipping")
            return 0.0, 0.0
        m0 = laplacian_variance(ref_img)
        self.metric_update.emit(m0, 0, 0, 1.0)
        self.log.emit(f"{name}: pos={p0:g} metric_ref={m0:.4g}")

        # -- coarse: try +dir, on decrease reverse and try -dir --
        best_metric = m0
        best_pos = p0
        coarse_history = [(p0, m0)]
        direction = +1
        reversed_once = False
        n_probes = 0
        cur_pos = p0
        min_overlap = float(self.cfg["min_overlap_frac"])
        roi_frac = float(self.cfg["roi_frac"])
        while n_probes < int(self.cfg["coarse_max_steps"]):
            if self._stop:
                break
            target = cur_pos + direction * coarse_step
            self._move(name, pv, target)
            cur_pos = target
            img = self._grab(min_elapsed=self.cfg["settle_s"])
            if img is None:
                self.log.emit(f"{name}: grab timeout at {target:g}")
                break
            metric, dy, dx, ovf = metric_on_overlap(ref_img, img, roi_frac)
            self.metric_update.emit(metric, dy, dx, ovf)
            self.log.emit(
                f"{name}: pos={target:g} metric={metric:.4g} "
                f"shift=({dy}, {dx}) overlap={ovf * 100:.0f}%"
            )
            if ovf < min_overlap:
                self.log.emit(
                    f"{name}: overlap {ovf * 100:.0f}% < "
                    f"{min_overlap * 100:.0f}% — sweep aborted"
                )
                break
            coarse_history.append((target, metric))
            n_probes += 1
            if metric > best_metric:
                best_metric = metric
                best_pos = target
                continue
            # metric decreased — reverse once
            if not reversed_once:
                reversed_once = True
                direction = -direction
                self._move(name, pv, p0)
                cur_pos = p0
                self.log.emit(f"{name}: reversing direction after decrease")
            else:
                break  # already reversed and now decreasing again → past both peaks

        # Move to best coarse position before fine pass
        self._move(name, pv, best_pos)
        cur_pos = best_pos

        # -- fine: ± N steps around best_pos --
        fine_step = coarse_step * float(self.cfg["fine_multiplier"])
        fine_max = int(self.cfg["fine_max_steps"])
        if fine_step > 0 and fine_max > 0:
            self.log.emit(f"{name}: fine pass @ step={fine_step:g}")
            probe_offsets = list(range(-fine_max, fine_max + 1))
            probe_offsets.sort(key=lambda k: abs(k))  # near-first for faster convergence
            for k in probe_offsets:
                if self._stop:
                    break
                if k == 0:
                    continue
                target = best_pos + k * fine_step
                self._move(name, pv, target)
                cur_pos = target
                img = self._grab(min_elapsed=self.cfg["settle_s"])
                if img is None:
                    self.log.emit(f"{name}: fine grab timeout at {target:g}")
                    continue
                metric, dy, dx, ovf = metric_on_overlap(ref_img, img, roi_frac)
                self.metric_update.emit(metric, dy, dx, ovf)
                self.log.emit(
                    f"{name}: fine pos={target:g} metric={metric:.4g} "
                    f"shift=({dy}, {dx}) overlap={ovf * 100:.0f}%"
                )
                if ovf < min_overlap:
                    continue
                if metric > best_metric:
                    best_metric = metric
                    best_pos = target

        # Final: leave the motor at the best position
        self._move(name, pv, best_pos)
        self.log.emit(f"{name}: sweep done. best_pos={best_pos:g} best_metric={best_metric:.4g}")
        return best_metric, best_pos - p0

    def _move(self, name, pv, target):
        try:
            caput_wait(pv, target, timeout=30.0)
        except Exception as ex:
            self.log.emit(f"{name}: move to {target:g} failed: {ex}")
            return
        rbv = caget_float(pv)
        pos = rbv if rbv is not None else target
        self.motor_moved.emit(name, pos)

    # ── Full cycle loop ─────────────────────────────────────────────────
    def run(self):
        try:
            if epics is None:
                raise RuntimeError("pyepics not installed")
            if pva is None:
                raise RuntimeError("pvaccess not installed")

            max_cycles = int(self.cfg["max_cycles"])
            conv_frac = float(self.cfg["convergence_frac"])
            prev_best = 0.0
            final_positions = {}
            for cycle in range(1, max_cycles + 1):
                if self._stop:
                    self.log.emit("Stopped by user")
                    break
                self.progress.emit(cycle, max_cycles)
                self.log.emit(f"=== cycle {cycle}/{max_cycles} ===")
                cycle_best = 0.0
                for name, pv, coarse_step in self._motors:
                    if self._stop:
                        break
                    m, _ = self._sweep_one(name, pv, coarse_step)
                    if m > cycle_best:
                        cycle_best = m
                    final_positions[name] = caget_float(pv)
                if self._stop:
                    break
                if prev_best > 0 and cycle_best > 0:
                    rel = (cycle_best - prev_best) / max(1e-12, prev_best)
                    self.log.emit(
                        f"cycle {cycle}: best_metric={cycle_best:.4g} "
                        f"(Δ={rel * 100:+.1f}%)"
                    )
                    if abs(rel) < conv_frac:
                        self.log.emit(f"converged (|Δ| < {conv_frac * 100:.1f}%)")
                        break
                else:
                    self.log.emit(f"cycle {cycle}: best_metric={cycle_best:.4g}")
                prev_best = cycle_best
            self.finished_ok.emit(final_positions)
        except Exception as ex:
            self.failed.emit(str(ex))


# ── Main window ──────────────────────────────────────────────────────────

class AutofocusGui(QtWidgets.QMainWindow):
    """Standalone autofocus GUI."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Autofocus — 32-ID TXM")
        self.resize(1200, 800)
        self.setStyleSheet(DARK_STYLESHEET)

        # Match pystream's plot styling — dark canvas, light lines/axes.
        pg.setConfigOption("background", "#1a1a1a")
        pg.setConfigOption("foreground", "#e0e0e0")

        self.cfg = dict(DEFAULTS)
        self._load_settings()

        self._worker = None
        self._grab_uid = None

        self._build_ui()
        # No auto-refresh of motor readbacks: with unreachable PVs each
        # caget blocks for its timeout and freezes the GUI on open. The
        # user can hit "Refresh" on the Optimize tab when they know the
        # PVs are set correctly.
        self._readback_timer = None

    # ── UI ──────────────────────────────────────────────────────────────
    def _build_ui(self):
        tabs = QtWidgets.QTabWidget()
        tabs.addTab(self._build_optimize_tab(), "Optimize")
        tabs.addTab(self._build_settings_tab(), "Settings")
        tabs.addTab(self._build_pvs_tab(), "PVs")
        self.setCentralWidget(tabs)

    def _build_optimize_tab(self):
        page = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(page)

        # Motor readback bar
        rb_row = QtWidgets.QHBoxLayout()
        self._rb_labels = {}
        for key, label in (("focal", "Focal"), ("pitch", "Pitch"), ("yaw", "Yaw")):
            box = QtWidgets.QGroupBox(label)
            gl = QtWidgets.QVBoxLayout()
            lbl = QtWidgets.QLabel("—")
            lbl.setStyleSheet("font-family: monospace; font-size: 13pt;")
            gl.addWidget(lbl)
            box.setLayout(gl)
            rb_row.addWidget(box)
            self._rb_labels[key] = lbl
        # Manual refresh — no auto-polling to avoid hangs on unreachable PVs.
        refresh_col = QtWidgets.QVBoxLayout()
        self.refresh_btn = QtWidgets.QPushButton("Refresh")
        self.refresh_btn.setToolTip(
            "Read the motor RBV PVs once. No auto-polling — hitting this on "
            "unset PVs blocks briefly per missing PV."
        )
        self.refresh_btn.clicked.connect(self._refresh_readbacks)
        refresh_col.addWidget(self.refresh_btn)
        refresh_col.addStretch()
        rb_row.addLayout(refresh_col)
        v.addLayout(rb_row)

        # Live image + metric (background/foreground set globally in __init__)
        self.image_view = pg.ImageView()
        self.image_view.ui.roiBtn.hide()
        self.image_view.ui.menuBtn.hide()
        v.addWidget(self.image_view, stretch=1)

        info_row = QtWidgets.QHBoxLayout()
        self.metric_label = QtWidgets.QLabel("metric = —")
        self.metric_label.setStyleSheet("font-family: monospace; font-size: 12pt;")
        info_row.addWidget(self.metric_label, stretch=1)
        self.shift_label = QtWidgets.QLabel("shift = —")
        self.shift_label.setStyleSheet("font-family: monospace;")
        info_row.addWidget(self.shift_label)
        self.overlap_label = QtWidgets.QLabel("overlap = —")
        self.overlap_label.setStyleSheet("font-family: monospace;")
        info_row.addWidget(self.overlap_label)
        v.addLayout(info_row)

        # Controls
        btn_row = QtWidgets.QHBoxLayout()
        self.grab_btn = QtWidgets.QPushButton("Grab current")
        self.grab_btn.clicked.connect(self._on_grab_clicked)
        btn_row.addWidget(self.grab_btn)
        self.start_btn = QtWidgets.QPushButton("Start Autofocus")
        self.start_btn.setStyleSheet(
            "background-color: #2b8; color: black; font-weight: bold; padding: 6px 12px;"
        )
        self.start_btn.clicked.connect(self._on_start)
        btn_row.addWidget(self.start_btn)
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.setStyleSheet(
            "background-color: #d33; color: white; font-weight: bold; padding: 6px 12px;"
        )
        self.stop_btn.clicked.connect(self._on_stop)
        btn_row.addWidget(self.stop_btn)
        btn_row.addStretch()
        self.progress_label = QtWidgets.QLabel("")
        btn_row.addWidget(self.progress_label)
        v.addLayout(btn_row)

        # Log
        self.log_view = QtWidgets.QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(2000)
        # Keep monospace but let the theme's dark background take over.
        self.log_view.setStyleSheet("font-family: monospace;")
        v.addWidget(self.log_view, stretch=1)
        return page

    def _build_settings_tab(self):
        page = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(page)

        self._settings_edits = {}
        for key, label in [
            ("focal_step_coarse",  "Focal coarse step (mm)"),
            ("pitch_step_coarse",  "Pitch coarse step"),
            ("yaw_step_coarse",    "Yaw coarse step"),
            ("coarse_max_steps",   "Coarse: max steps per direction"),
            ("fine_multiplier",    "Fine step = coarse × this"),
            ("fine_max_steps",     "Fine: max steps ± around coarse best"),
            ("settle_s",           "Motor + camera settle (s)"),
            ("grab_timeout_s",     "Frame grab timeout (s)"),
            ("roi_frac",           "Metric ROI (fraction of overlap)"),
            ("min_overlap_frac",   "Abort sweep below overlap fraction"),
            ("convergence_frac",   "Convergence fractional Δ / cycle"),
            ("max_cycles",         "Max autofocus cycles"),
        ]:
            edit = QtWidgets.QLineEdit(str(self.cfg[key]))
            self._settings_edits[key] = edit
            form.addRow(label + ":", edit)

        save_btn = QtWidgets.QPushButton("Save Settings")
        save_btn.clicked.connect(self._save_settings_from_ui)
        form.addRow("", save_btn)
        return page

    def _build_pvs_tab(self):
        page = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(page)

        self._pv_edits = {}
        for key, label in [
            ("focal_pv",           "Focal distance PV"),
            ("pitch_pv",           "Focus pitch PV"),
            ("yaw_pv",             "Focus yaw PV"),
            ("detector_pv",        "Detector PVA channel"),
            ("cam_acquire_pv",     "Camera Acquire PV"),
            ("cam_acquire_rbv_pv", "Camera Acquire_RBV PV"),
        ]:
            edit = QtWidgets.QLineEdit(str(self.cfg[key]))
            self._pv_edits[key] = edit
            form.addRow(label + ":", edit)

        save_btn = QtWidgets.QPushButton("Save PVs")
        save_btn.clicked.connect(self._save_settings_from_ui)
        form.addRow("", save_btn)
        return page

    # ── Settings I/O ────────────────────────────────────────────────────
    def _load_settings(self):
        try:
            with open(SETTINGS_FILE) as fh:
                stored = json.load(fh)
            for k, v in stored.items():
                if k in self.cfg:
                    self.cfg[k] = v
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            pass

    def _save_settings_from_ui(self):
        # Coalesce values from both tabs into self.cfg
        for k, w in getattr(self, "_settings_edits", {}).items():
            self.cfg[k] = self._parse_like_default(k, w.text())
        for k, w in getattr(self, "_pv_edits", {}).items():
            self.cfg[k] = w.text().strip()
        try:
            os.makedirs(SETTINGS_DIR, exist_ok=True)
            with open(SETTINGS_FILE, "w") as fh:
                json.dump(self.cfg, fh, indent=2)
            self._append_log(f"settings saved to {SETTINGS_FILE}")
        except OSError as ex:
            self._append_log(f"could not save settings: {ex}")

    def _parse_like_default(self, key, text):
        default = DEFAULTS.get(key)
        if isinstance(default, bool):
            return text.strip().lower() in ("1", "true", "yes", "on")
        if isinstance(default, int):
            try:
                return int(float(text))
            except ValueError:
                return default
        if isinstance(default, float):
            try:
                return float(text)
            except ValueError:
                return default
        return text.strip()

    # ── Callbacks ───────────────────────────────────────────────────────
    def _refresh_readbacks(self):
        for key, pv_key in (("focal", "focal_pv"), ("pitch", "pitch_pv"), ("yaw", "yaw_pv")):
            rbv = caget_float(self.cfg[pv_key])
            self._rb_labels[key].setText("—" if rbv is None else f"{rbv:g}")

    def _on_grab_clicked(self):
        try:
            img, uid = grab_image(
                self.cfg["detector_pv"],
                prev_uid=self._grab_uid,
                min_elapsed=0.0,
                timeout=float(self.cfg["grab_timeout_s"]),
            )
        except Exception as ex:
            self._append_log(f"grab failed: {ex}")
            return
        if img is None:
            self._append_log("grab timed out")
            return
        self._grab_uid = uid
        self.image_view.setImage(_to_gray_float(img).T, autoLevels=True)
        m = laplacian_variance(img)
        self.metric_label.setText(f"metric = {m:.4g}")
        self.shift_label.setText("shift = —")
        self.overlap_label.setText("overlap = —")
        self._append_log(f"grab: metric={m:.4g} shape={img.shape}")

    def _on_start(self):
        self._save_settings_from_ui()
        if self._worker is not None:
            return
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self._append_log("=== autofocus start ===")
        self._worker = AutofocusWorker(self.cfg)
        self._worker.log.connect(self._append_log)
        self._worker.metric_update.connect(self._on_metric_update)
        self._worker.motor_moved.connect(self._on_motor_moved)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._on_worker_thread_finished)
        self._worker.start()

    def _on_stop(self):
        if self._worker is not None:
            self._worker.stop()
            self._append_log("stop requested")

    def _on_metric_update(self, metric, dy, dx, overlap_frac):
        self.metric_label.setText(f"metric = {metric:.4g}")
        self.shift_label.setText(f"shift = ({dy}, {dx})")
        self.overlap_label.setText(f"overlap = {overlap_frac * 100:.0f}%")

    def _on_motor_moved(self, name, position):
        lbl = self._rb_labels.get(name)
        if lbl is not None:
            lbl.setText(f"{position:g}")

    def _on_progress(self, cycle, total):
        self.progress_label.setText(f"cycle {cycle}/{total}")

    def _on_finished(self, positions):
        self._append_log(f"=== autofocus done: {positions} ===")

    def _on_failed(self, msg):
        self._append_log(f"=== autofocus FAILED: {msg} ===")

    def _on_worker_thread_finished(self):
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self._worker = None
        self.progress_label.setText("")

    def _append_log(self, msg):
        ts = time.strftime("%H:%M:%S")
        self.log_view.appendPlainText(f"[{ts}] {msg}")

    def closeEvent(self, event):
        if self._worker is not None:
            self._worker.stop()
            self._worker.wait(2000)
        super().closeEvent(event)


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv)
    win = AutofocusGui()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
