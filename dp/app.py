"""Qt window: animated double pendulum with fading trail + Lyapunov map picker."""
import math
import threading
import time

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from . import lyapunov, physics

SIM_DT = 1.0 / 1200.0      # integrator step (s)
RECORD_EVERY = 4           # trail point every 4 steps (300 Hz)
MAX_STEPS_PER_FRAME = 240  # don't try to catch up more than 0.2 s after a stall
FADE_MIN, FADE_MAX = 0.5, 60.0
TRAIL_RGB = (64, 196, 255)
DEFAULT_LEVEL_HI = 1.6       # colour scale top until the global map is known
DETAIL_CHOICES = (128, 200, 300, 400)
DETAIL_DEFAULT = 200
DETAIL_DEBOUNCE_MS = 450


class Trail:
    """Trail of the lower bob. Opacity falls linearly with age.

    Points are stored in time order, so each band of ages is a contiguous slice.
    The trail is drawn as N_BANDS polylines, each with a fixed opacity.
    """

    N_BANDS = 48
    CAPACITY = 300_000

    def __init__(self, plot_item):
        self.xy = np.empty((self.CAPACITY, 2))
        self.t = np.empty(self.CAPACITY)
        self.start = 0
        self.n = 0
        self.curves = []
        for k in range(self.N_BANDS):
            alpha = int(255 * (1.0 - (k + 0.5) / self.N_BANDS))
            pen = pg.mkPen(color=(*TRAIL_RGB, alpha), width=2, capStyle=QtCore.Qt.FlatCap)
            c = pg.PlotCurveItem(pen=pen, antialias=True)
            c.setZValue(-1)
            plot_item.addItem(c)
            self.curves.append(c)
        self.full_pen = pg.mkPen(color=(*TRAIL_RGB, 255), width=2)
        self.band0_pen = self.curves[0].opts["pen"]

    def clear(self):
        self.start = self.n = 0
        for c in self.curves:
            c.setData([], [])

    def append(self, xy, times):
        k = len(times)
        if k == 0:
            return
        if self.n + k > self.CAPACITY:
            # Compact; if still too full (no-fade mode), drop the oldest half.
            keep_from = self.start
            if self.n - keep_from + k > self.CAPACITY // 2:
                keep_from = max(keep_from, self.n - self.CAPACITY // 2)
            m = self.n - keep_from
            self.xy[:m] = self.xy[keep_from:self.n]
            self.t[:m] = self.t[keep_from:self.n]
            self.start, self.n = 0, m
        self.xy[self.n:self.n + k] = xy
        self.t[self.n:self.n + k] = times
        self.n += k

    def render(self, now, fade, no_fade):
        t = self.t[self.start:self.n]
        xy = self.xy[self.start:self.n]
        if no_fade:
            self.curves[0].setPen(self.full_pen)
            self.curves[0].setData(xy[:, 0], xy[:, 1])
            for c in self.curves[1:]:
                c.setData([], [])
            return
        self.curves[0].setPen(self.band0_pen)
        # Forget points that have fully faded.
        cut = int(np.searchsorted(t, now - fade))
        self.start += cut
        t, xy = t[cut:], xy[cut:]
        # Band k (0 = newest) holds ages in [k, k+1) * fade / N_BANDS.
        edges = now - np.arange(self.N_BANDS + 1) * (fade / self.N_BANDS)
        idx = np.searchsorted(t, edges[::-1])[::-1]  # idx[k] = first point with time >= edges[k]
        for k, c in enumerate(self.curves):
            lo, hi = idx[k + 1], idx[k]
            hi = min(hi + 1, len(t))  # overlap one point so bands join up
            if hi - lo >= 2:
                c.setData(xy[lo:hi, 0], xy[lo:hi, 1])
            else:
                c.setData([], [])


class MapWorker(QtCore.QThread):
    """Background thread for all Lyapunov computations.

    Loads (or computes and caches) the global map first, then runs zoomed detail jobs.
    Only one numba parallel computation runs at a time. A newer detail request
    cancels the one in progress.
    """

    global_partial = QtCore.Signal(object, float)     # lam so far, fraction done
    global_done = QtCore.Signal(object)
    detail_partial = QtCore.Signal(int, object, float)  # job id, lam so far, fraction
    detail_done = QtCore.Signal(int, object)

    def __init__(self):
        super().__init__()
        self._cond = threading.Condition()
        self._pending = None
        self._quit = False
        self.job_id = 0

    def submit_detail(self, rect_rad, n1, n2):
        """rect_rad = (t1_lo, t1_hi, t2_lo, t2_hi). Returns the job id."""
        with self._cond:
            self.job_id += 1
            self._pending = (self.job_id, rect_rad, n1, n2)
            self._cond.notify()
            return self.job_id

    def cancel_detail(self):
        with self._cond:
            self.job_id += 1
            self._pending = None

    def stop(self):
        with self._cond:
            self._quit = True
            self._cond.notify()
        self.wait()

    def run(self):
        lam = lyapunov.load_map()
        if lam is None:
            lam = lyapunov.compute_map(
                partial=lambda a, f: self.global_partial.emit(a.copy(), f),
                should_stop=lambda: self._quit)
            if lam is None:
                return
            lyapunov.save_map(lam)
        self.global_done.emit(lam)
        while True:
            with self._cond:
                while self._pending is None and not self._quit:
                    self._cond.wait()
                if self._quit:
                    return
                jid, rect, n1, n2 = self._pending
                self._pending = None
            res = lyapunov.compute_region(
                *rect, n1, n2,
                partial=lambda a, f, jid=jid: self.detail_partial.emit(jid, a.copy(), f),
                should_stop=lambda jid=jid: self._quit or jid != self.job_id)
            if res is not None:
                self.detail_done.emit(jid, res)


class AngleControl(QtWidgets.QWidget):
    """Slider + spin box for one angle in degrees."""

    changed = QtCore.Signal(float)

    def __init__(self, label):
        super().__init__()
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lab = QtWidgets.QLabel(label)
        lab.setMinimumWidth(28)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(-1800, 1800)
        self.spin = QtWidgets.QDoubleSpinBox()
        self.spin.setRange(-180.0, 180.0)
        self.spin.setDecimals(4)  # fine enough to pick points inside small islands
        self.spin.setSingleStep(0.1)
        self.spin.setSuffix(" °")
        self.spin.setKeyboardTracking(False)
        lay.addWidget(lab)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)
        self.slider.valueChanged.connect(lambda v: self._set(v / 10.0, emit=True))
        self.spin.valueChanged.connect(lambda v: self._set(v, emit=True))

    def value(self):
        return self.spin.value()

    def _set(self, deg, emit):
        deg = max(-180.0, min(180.0, deg))
        for w, v in ((self.slider, int(round(deg * 10))), (self.spin, deg)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        if emit:
            self.changed.emit(deg)

    def set_value(self, deg):
        self._set(deg, emit=False)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, theta1=120.0, theta2=-10.0):
        super().__init__()
        self.setWindowTitle("Double Pendulum")
        self.resize(1400, 820)

        self.lam = None
        self.running = False
        self.state = np.zeros(4)
        self.sim_time = 0.0
        self.e0 = 0.0
        self._last_wall = None
        self._xy_buf = np.empty((MAX_STEPS_PER_FRAME // RECORD_EVERY + 1, 2))

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)

        # ---------------- Pendulum view ----------------
        self.pend_plot = pg.PlotWidget()
        pi = self.pend_plot.getPlotItem()
        pi.setAspectLocked(True)
        reach = physics.L1 + physics.L2
        pi.setRange(xRange=(-reach * 1.08, reach * 1.08), yRange=(-reach * 1.08, reach * 1.08),
                    padding=0)
        pi.setMouseEnabled(False, False)
        pi.hideButtons()
        pi.setMenuEnabled(False)
        pi.hideAxis("left")
        pi.hideAxis("bottom")
        self.trail = Trail(pi)
        self.rods = pg.PlotDataItem(pen=pg.mkPen((220, 220, 220), width=3))
        self.bobs = pg.ScatterPlotItem(pen=pg.mkPen("w", width=1))
        self._bob_sizes = [16, 18]
        self._bob_brushes = [pg.mkBrush(255, 170, 60), pg.mkBrush(*TRAIL_RGB)]
        pivot = pg.ScatterPlotItem([0], [0], size=8, brush=pg.mkBrush(150, 150, 150), pen=None)
        for item in (self.rods, pivot, self.bobs):
            pi.addItem(item)
        root.addWidget(self.pend_plot, 5)

        # ---------------- Right panel ----------------
        right = QtWidgets.QVBoxLayout()
        root.addLayout(right, 4)

        self.map_plot = pg.PlotWidget()
        mp = self.map_plot.getPlotItem()
        mp.setTitle("Largest Lyapunov exponent (released from rest)")
        mp.setLabel("bottom", "θ1  upper arm (°)")
        mp.setLabel("left", "θ2  lower arm (°)")
        mp.setAspectLocked(True)
        mp.hideButtons()
        mp.setMenuEnabled(False)
        vb = mp.vb
        # Limits a bit wider than the map: the panel is rarely square and the aspect is
        # locked, so one axis must be able to show more than 360° in full view.
        vb.setLimits(xMin=-260, xMax=260, yMin=-260, yMax=260, minXRange=1e-4, minYRange=1e-4)
        mp.setRange(xRange=(-180, 180), yRange=(-180, 180), padding=0)
        self.level_hi = DEFAULT_LEVEL_HI
        self.map_img = pg.ImageItem()      # global map
        self.detail_img = pg.ImageItem()   # recomputed view of the zoomed region
        self.detail_img.setZValue(1)
        mp.addItem(self.map_img)
        mp.addItem(self.detail_img)
        self.marker = pg.TargetItem(pos=(theta1, theta2), size=16, movable=True,
                                    pen=pg.mkPen((0, 255, 160), width=2),
                                    hoverPen=pg.mkPen((180, 255, 220), width=2))
        self.marker.setZValue(10)
        mp.addItem(self.marker)
        self.marker.sigPositionChanged.connect(self._marker_moved)
        self.map_plot.scene().sigMouseClicked.connect(self._map_clicked)
        self.cbar = pg.ColorBarItem(values=(0.0, self.level_hi), colorMap=pg.colormap.get("inferno"),
                                    label="λ (1/s)", interactive=False)
        self.cbar.setImageItem([self.map_img, self.detail_img], insert_in=mp)
        right.addWidget(self.map_plot, 1)

        # Zoom controls + status
        zrow = QtWidgets.QHBoxLayout()
        self.box_zoom = QtWidgets.QPushButton("Box zoom")
        self.box_zoom.setCheckable(True)
        self.box_zoom.setToolTip("When on, drag a rectangle on the map to zoom into it")
        self.box_zoom.toggled.connect(
            lambda on: vb.setMouseMode(vb.RectMode if on else vb.PanMode))
        full_btn = QtWidgets.QPushButton("Full view")
        full_btn.clicked.connect(self.full_view)
        center_btn = QtWidgets.QPushButton("Center on marker")
        center_btn.clicked.connect(self._center_on_marker)
        self.detail_combo = QtWidgets.QComboBox()
        for n in DETAIL_CHOICES:
            self.detail_combo.addItem(f"{n} px", n)
        self.detail_combo.setCurrentIndex(DETAIL_CHOICES.index(DETAIL_DEFAULT))
        self.detail_combo.setToolTip("Resolution of the recomputed map when zoomed in "
                                     "(time grows with the square)")
        self.detail_combo.currentIndexChanged.connect(lambda _: self._request_detail())
        zrow.addWidget(self.box_zoom)
        zrow.addWidget(full_btn)
        zrow.addWidget(center_btn)
        zrow.addStretch(1)
        zrow.addWidget(QtWidgets.QLabel("Zoom detail"))
        zrow.addWidget(self.detail_combo)
        right.addLayout(zrow)
        self.map_status = QtWidgets.QLabel("Loading Lyapunov map…")
        self.map_status.setStyleSheet("color: gray")
        right.addWidget(self.map_status)

        self._detail_job = None    # (job id, QRectF in degrees, n1, n2)
        self._detail_timer = QtCore.QTimer(self)
        self._detail_timer.setSingleShot(True)
        self._detail_timer.setInterval(DETAIL_DEBOUNCE_MS)
        self._detail_timer.timeout.connect(self._request_detail)
        vb.sigRangeChanged.connect(lambda *_: self._detail_timer.start())

        # Starting angles
        box = QtWidgets.QGroupBox("Starting angles (measured from straight down)")
        bl = QtWidgets.QVBoxLayout(box)
        self.a1 = AngleControl("θ1")
        self.a2 = AngleControl("θ2")
        self.a1.set_value(theta1)
        self.a2.set_value(theta2)
        self.a1.changed.connect(lambda _: self._angles_changed())
        self.a2.changed.connect(lambda _: self._angles_changed())
        bl.addWidget(self.a1)
        bl.addWidget(self.a2)
        right.addWidget(box)

        # Trail
        box = QtWidgets.QGroupBox("Trail")
        tl = QtWidgets.QHBoxLayout(box)
        tl.addWidget(QtWidgets.QLabel("Fade time"))
        self.fade_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.fade_slider.setRange(0, 1000)
        self.fade_label = QtWidgets.QLabel()
        self.fade_label.setMinimumWidth(56)
        self.no_fade = QtWidgets.QCheckBox("No fade")
        self.fade_slider.valueChanged.connect(self._fade_changed)
        self.no_fade.toggled.connect(lambda on: self.fade_slider.setEnabled(not on))
        self.no_fade.toggled.connect(lambda _: self._redraw_trail())
        clear_btn = QtWidgets.QPushButton("Clear")
        clear_btn.clicked.connect(self.trail.clear)
        tl.addWidget(self.fade_slider, 1)
        tl.addWidget(self.fade_label)
        tl.addWidget(self.no_fade)
        tl.addWidget(clear_btn)
        self._set_fade(5.0)
        right.addWidget(box)

        # Buttons + readout
        row = QtWidgets.QHBoxLayout()
        self.run_btn = QtWidgets.QPushButton("Start")
        self.run_btn.setMinimumHeight(34)
        self.run_btn.clicked.connect(self.toggle_run)
        reset_btn = QtWidgets.QPushButton("Reset")
        reset_btn.setMinimumHeight(34)
        reset_btn.clicked.connect(self.reset)
        row.addWidget(self.run_btn, 2)
        row.addWidget(reset_btn, 1)
        right.addLayout(row)
        self.readout = QtWidgets.QLabel()
        self.readout.setTextFormat(QtCore.Qt.RichText)
        f = self.readout.font()
        f.setFamily("Menlo")
        self.readout.setFont(f)
        right.addWidget(self.readout)

        QtGui.QShortcut(QtGui.QKeySequence("Space"), self, activated=self.toggle_run)
        QtGui.QShortcut(QtGui.QKeySequence("R"), self, activated=self.reset)

        self.timer = QtCore.QTimer(self)
        self.timer.setTimerType(QtCore.Qt.PreciseTimer)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self._tick)

        self.reset()

        self.worker = MapWorker()
        self.worker.global_partial.connect(self._global_partial)
        self.worker.global_done.connect(self._global_done)
        self.worker.detail_partial.connect(self._detail_partial)
        self.worker.detail_done.connect(self._detail_done)
        self.worker.start()

    def closeEvent(self, ev):
        self.timer.stop()
        self.worker.stop()
        super().closeEvent(ev)

    # ---------------- Lyapunov map ----------------
    def _show_global(self, lam):
        # NaN (not yet computed) pixels are drawn transparent.
        self.map_img.setImage(lam, levels=(0.0, self.level_hi))
        self.map_img.setRect(QtCore.QRectF(-180, -180, 360, 360))  # must follow setImage

    def _global_partial(self, lam, frac):
        self._show_global(lam)
        self.map_status.setText(f"Computing global {lam.shape[0]}×{lam.shape[1]} map "
                                f"(first run only)… {frac * 100:.0f}%")

    def _global_done(self, lam):
        self.lam = lam
        self.level_hi = float(np.percentile(lam, 99.5))
        self.cbar.setLevels((0.0, self.level_hi))
        self._show_global(lam)
        self.map_status.setText(self._idle_status())
        self._request_detail()

    def _idle_status(self):
        px = 360.0 / lyapunov.N
        return (f"Global map {lyapunov.N}×{lyapunov.N} ({px:.2f}°/px). Scroll to zoom, drag to pan; "
                "zoomed views are recomputed at full detail.")

    def _view_rect(self):
        (x0, x1), (y0, y1) = self.map_plot.getPlotItem().vb.viewRange()
        x0, x1 = max(-180.0, x0), min(180.0, x1)
        y0, y1 = max(-180.0, y0), min(180.0, y1)
        return QtCore.QRectF(x0, y0, x1 - x0, y1 - y0)

    def _request_detail(self):
        """Recompute the visible region if it is zoomed in past the global map's resolution."""
        if self.lam is None:
            return  # called again once the global map is ready
        r = self._view_rect()
        res = self.detail_combo.currentData()
        global_px = 360.0 / lyapunov.N
        if r.width() <= 0 or r.height() <= 0 or max(r.width(), r.height()) / global_px >= res:
            # The global map is already at least as sharp as a recompute would be.
            self.worker.cancel_detail()
            self._detail_job = None
            self.detail_img.clear()
            self.map_status.setText(self._idle_status())
            return
        if r.width() >= r.height():
            n1, n2 = res, max(8, round(res * r.height() / r.width()))
        else:
            n1, n2 = max(8, round(res * r.width() / r.height())), res
        rad = (math.radians(r.left()), math.radians(r.right()),
               math.radians(r.top()), math.radians(r.bottom()))  # QRectF top = min y
        jid = self.worker.submit_detail(rad, n1, n2)
        self._detail_job = (jid, r, n1, n2)
        self.map_status.setText(f"Detail {n1}×{n2} over {self._fmt_deg(r.width())}"
                                f"×{self._fmt_deg(r.height())}: starting…")

    @staticmethod
    def _fmt_deg(v):
        return f"{v:.3g}°"

    def _detail_partial(self, jid, lam, frac):
        if self._detail_job is None or jid != self._detail_job[0]:
            return
        _, r, n1, n2 = self._detail_job
        self.detail_img.setImage(lam, levels=(0.0, self.level_hi))
        self.detail_img.setRect(r)
        self.map_status.setText(f"Detail {n1}×{n2} over {self._fmt_deg(r.width())}"
                                f"×{self._fmt_deg(r.height())}: {frac * 100:.0f}%")

    def _detail_done(self, jid, lam):
        if self._detail_job is None or jid != self._detail_job[0]:
            return
        _, r, n1, n2 = self._detail_job
        self.detail_img.setImage(lam, levels=(0.0, self.level_hi))
        self.detail_img.setRect(r)
        self.map_status.setText(f"Detail {n1}×{n2} over {self._fmt_deg(r.width())}"
                                f"×{self._fmt_deg(r.height())} "
                                f"({self._fmt_deg(r.width() / n1)}/px) ✓")

    def full_view(self):
        self.map_plot.getPlotItem().vb.setRange(xRange=(-180, 180), yRange=(-180, 180), padding=0)

    def _center_on_marker(self):
        vb = self.map_plot.getPlotItem().vb
        (x0, x1), (y0, y1) = vb.viewRange()
        p = self.marker.pos()
        hw, hh = (x1 - x0) / 2, (y1 - y0) / 2
        vb.setRange(xRange=(p.x() - hw, p.x() + hw), yRange=(p.y() - hh, p.y() + hh), padding=0)

    def _map_clicked(self, ev):
        vb = self.map_plot.getPlotItem().vb
        if ev.button() != QtCore.Qt.LeftButton or not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        p = vb.mapSceneToView(ev.scenePos())
        if -180 <= p.x() <= 180 and -180 <= p.y() <= 180:
            self.a1.set_value(p.x())
            self.a2.set_value(p.y())
            self._angles_changed()

    def _marker_moved(self):
        p = self.marker.pos()
        x, y = max(-180.0, min(180.0, p.x())), max(-180.0, min(180.0, p.y()))
        if (x, y) != (p.x(), p.y()):
            self._set_marker(x, y)
        self.a1.set_value(x)
        self.a2.set_value(y)
        self._angles_changed(move_marker=False)

    def _set_marker(self, x, y):
        self.marker.blockSignals(True)
        self.marker.setPos(x, y)
        self.marker.blockSignals(False)

    # ---------------- Controls ----------------
    def _angles_changed(self, move_marker=True):
        if move_marker:
            self._set_marker(self.a1.value(), self.a2.value())
        self.reset()

    def _fade_time(self):
        v = self.fade_slider.value() / 1000.0
        return FADE_MIN * (FADE_MAX / FADE_MIN) ** v

    def _set_fade(self, seconds):
        v = math.log(seconds / FADE_MIN) / math.log(FADE_MAX / FADE_MIN)
        self.fade_slider.setValue(int(round(v * 1000)))
        self._fade_changed()

    def _fade_changed(self, *_):
        s = self._fade_time()
        self.fade_label.setText(f"{s:.1f} s" if s < 10 else f"{s:.0f} s")
        self._redraw_trail()

    def _redraw_trail(self):
        self.trail.render(self.sim_time, self._fade_time(), self.no_fade.isChecked())

    def toggle_run(self):
        self.running = not self.running
        self.run_btn.setText("Pause" if self.running else "Start")
        if self.running:
            self._last_wall = time.perf_counter()
            self.timer.start()
        else:
            self.timer.stop()

    def reset(self):
        if self.running:
            self.toggle_run()
        self.state[:] = (math.radians(self.a1.value()), math.radians(self.a2.value()), 0.0, 0.0)
        self.sim_time = 0.0
        self.e0 = physics.energy(self.state)
        # Exact exponent for this start (a few ms), not the nearest map pixel.
        self.start_lambda = lyapunov.exponent_at(self.state[0], self.state[1])
        self.trail.clear()
        self._draw_pendulum()
        self._update_readout()

    # ---------------- Animation ----------------
    def _tick(self):
        now = time.perf_counter()
        elapsed = now - self._last_wall
        self._last_wall = now
        n = min(MAX_STEPS_PER_FRAME, int(round(elapsed / SIM_DT)))
        n -= n % RECORD_EVERY
        if n <= 0:
            return
        k = physics.advance(self.state, SIM_DT, n, RECORD_EVERY, self._xy_buf)
        times = self.sim_time + SIM_DT * RECORD_EVERY * np.arange(1, k + 1)
        self.sim_time += n * SIM_DT
        self.trail.append(self._xy_buf[:k], times)
        self._redraw_trail()
        self._draw_pendulum()
        self._update_readout()

    def _draw_pendulum(self):
        (x1, y1), (x2, y2) = physics.positions(self.state)
        self.rods.setData([0.0, x1, x2], [0.0, y1, y2])
        self.bobs.setData([x1, x2], [y1, y2], size=self._bob_sizes, brush=self._bob_brushes)

    def _update_readout(self):
        lam_s = f"{self.start_lambda:.3f} 1/s"
        e = physics.energy(self.state)
        scale = (physics.M1 + physics.M2) * physics.G * physics.L1  # E can be ~0
        drift = abs(e - self.e0) / scale
        self.readout.setText(
            f"t = {self.sim_time:7.2f} s &nbsp;&nbsp; λ(start) = {lam_s}<br>"
            f"E = {e:8.4f} J &nbsp;&nbsp; energy drift = {drift:.1e}"
            "<br><span style='color:gray'>Space: start/pause &nbsp; R: reset</span>")


def run():
    pg.setConfigOptions(antialias=True)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = MainWindow()
    win.show()
    app.exec()
