"""Raster mask editing. A stroke changes a draft, never an aligned file."""
import cv2
import numpy as np
from PyQt5 import QtCore as QtC, QtGui as QtG, QtWidgets as QtW

Qt = QtC.Qt


def bucket_region(lab, mask, point, tolerance):
    """Find connected colors near the seed, on one side of the draft boundary."""
    x, y = point
    h, w = mask.shape
    included = mask[y, x] >= .5
    # OpenCV requires a one-pixel border. Mark barriers as 1 and the fill as 2.
    area = np.zeros((h + 2, w + 2), np.uint8)
    area[1:-1, 1:-1] = (mask >= .5) != included
    # The 8-bit Lab representation scales L from 0..100 to 0..255.
    limit = (round(tolerance * 2.55), tolerance, tolerance)
    flags = 4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (2 << 8)
    cv2.floodFill(lab, area, (x, y), 0, limit, limit, flags)
    return area[1:-1, 1:-1] == 2


def _overlay(image, alpha, opacity):
    """Blend the green tint in strips to limit float buffers during brush drags."""
    pixels = np.empty_like(image)
    for top in range(0, len(image), 64):
        rows = slice(top, top + 64)
        rgb = image[rows]
        weight = alpha[rows] * (opacity / 100)
        delta = cv2.subtract((0, 233, 184), rgb, dtype=cv2.CV_32F)
        cv2.multiply(delta, cv2.merge([weight] * 3), dst=delta)
        cv2.add(delta, rgb, dst=delta, dtype=cv2.CV_32F)
        pixels[rows] = delta
    return pixels


class MaskCanvas(QtW.QWidget):
    changed = QtC.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)
        self.setMinimumSize(210, 210)
        self.setFocusPolicy(Qt.StrongFocus)
        self.image = None
        self.radius = 5
        self.bucket = False
        self.tolerance = 10
        self.erase = self.peek = False
        self.opacity = 40
        self.view = 0
        self.stroke = self.cursor_pos = self.drag = None

    def load(self, bgr, mask):
        self.finish()
        self.image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if mask.shape[0] > self.image.shape[0]:
            self.image = cv2.resize(self.image, mask.shape[::-1], interpolation=cv2.INTER_LINEAR)
        self.initial = np.ascontiguousarray(mask, dtype=np.float32).copy()
        self.mask = self.initial.copy()
        self.past, self.future = [], []
        self.anchor = self.last_value = None
        self.lab = None
        self.strokes = self.undos = 0
        self.peek = False
        self.cursor_pos = None
        self.fit()
        self.refresh()

    def fit(self):
        self.zoom = 1.0
        self.pan = QtC.QPointF()
        self.update()

    def rects(self):
        side = min(self.width(), self.height()) * self.zoom
        x = (self.width() - side) / 2 + self.pan.x()
        y = (self.height() - side) / 2 + self.pan.y()
        return QtC.QRectF(x, y, side, side)

    def resizeEvent(self, event):
        if self.image is not None:
            self.clamp_pan()
        super().resizeEvent(event)

    def pixel(self, pos):
        rect = self.rects()
        x, y = (pos.x() - rect.left()) / rect.width(), (pos.y() - rect.top()) / rect.height()
        if 0 <= x < 1 and 0 <= y < 1:
            return int(x * self.mask.shape[1]), int(y * self.mask.shape[0])

    def refresh(self):
        if self.image is None:
            return
        self.region_key = None
        pixels = self.image
        if not self.peek and self.view != 1:
            alpha = self.mask
            if alpha.shape != pixels.shape[:2]:
                alpha = cv2.resize(alpha, pixels.shape[1::-1], interpolation=cv2.INTER_NEAREST_EXACT)
            if self.view == 2:
                pixels = cv2.cvtColor(np.uint8(alpha * 255), cv2.COLOR_GRAY2RGB)
            else:
                pixels = _overlay(pixels, alpha, self.opacity)
                contours = cv2.findContours(np.uint8(alpha >= .5), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
                cv2.drawContours(pixels, contours, -1, (80, 255, 230), 1)
        h, w = pixels.shape[:2]
        self.frame = QtG.QImage(pixels.data, w, h, pixels.strides[0], QtG.QImage.Format_RGB888).copy()
        self.update()

    def fill_region(self, pt):
        if self.lab is None:
            rgb = cv2.resize(self.image, self.mask.shape[::-1], interpolation=cv2.INTER_AREA)
            self.lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        key = (pt, self.tolerance)
        if key != self.region_key:
            self.region = bucket_region(self.lab, self.mask, pt, self.tolerance)
            h, w = self.region.shape
            tint = QtG.QColor("#ff556e" if self.mask[pt[1], pt[0]] >= .5 else "#ffdb58")
            tint.setAlpha(165)
            preview = QtG.QImage(self.region.data, w, h, self.region.strides[0], QtG.QImage.Format_Indexed8)
            preview.setColorTable([0, tint.rgba()])
            self.fill_preview = preview.copy()
            self.region_key = key
        return self.region

    def paintEvent(self, event):
        painter = QtG.QPainter(self)
        painter.fillRect(self.rect(), QtG.QColor("#151920"))
        if self.image is None:
            return
        area = self.rects()
        painter.drawImage(area, self.frame)
        if self.cursor_pos is None or self.peek or self.view == 1 or self.drag is not None:
            return
        pt = self.pixel(self.cursor_pos)
        if pt is None:
            return
        if self.bucket:
            self.fill_region(pt)
            painter.drawImage(area, self.fill_preview)
        else:
            radius = (self.radius + .5) * area.width() / self.mask.shape[1]
            erase = self.erase if self.stroke is None else not self.value
            painter.setRenderHint(QtG.QPainter.Antialiasing)
            for color, width in (("#141414", 3), ("#ff856b" if erase else "#ffffff", 1.5)):
                painter.setPen(QtG.QPen(QtG.QColor(color), width))
                painter.drawEllipse(self.cursor_pos, radius, radius)

    def wheelEvent(self, event):
        if self.image is None or self.stroke is not None:
            return
        pos = event.position()
        factor = 1.25 ** (event.angleDelta().y() / 120)
        zoom = min(12., max(1., self.zoom * factor))
        delta = pos - self.rects().center()
        self.pan += delta * (1 - zoom / self.zoom)
        self.zoom = zoom
        self.clamp_pan()
        self.update()

    def clamp_pan(self):
        limit = min(self.width(), self.height()) * (self.zoom - 1) / 2
        self.pan = QtC.QPointF(*(max(-limit, min(limit, v)) for v in (self.pan.x(), self.pan.y())))

    def mousePressEvent(self, event):
        if self.image is None or self.stroke is not None:
            return
        self.setFocus()
        pos = event.localPos()
        if event.button() == Qt.MiddleButton:
            self.drag = pos
        elif (event.button() in (Qt.LeftButton, Qt.RightButton) and self.pixel(pos)
              and not self.peek and self.view != 1 and self.drag is None):
            if self.bucket:
                pt = self.pixel(pos)
                value = int(event.button() == Qt.LeftButton)
                if (self.mask[pt[1], pt[0]] >= .5) != value:
                    region = self.fill_region(pt)
                    before = self.mask.copy()
                    self.mask[region] = value
                    self.strokes += 1
                    self.anchor = self.cursor_pos = None
                    self.refresh()
                    self.remember(before)
                return
            self.stroke = self.mask.copy()
            self.button = event.button()
            self.value = int(self.button == Qt.LeftButton and not self.erase)
            join = event.modifiers() & Qt.ShiftModifier and self.value == self.last_value
            self.previous = self.anchor if join and self.anchor != self.pixel(pos) else None
            self.draw_to(pos)

    def draw_to(self, pos):
        self.cursor_pos = pos
        pt = self.pixel(pos)
        if pt is not None and pt != self.previous:
            if self.previous is not None:
                cv2.line(self.mask, self.previous, pt, self.value, max(1, 2 * self.radius))
            else:
                cv2.circle(self.mask, pt, self.radius, self.value, -1)
            self.refresh()
        self.previous = pt

    def mouseMoveEvent(self, event):
        pos = self.cursor_pos = event.localPos()
        if self.drag is not None:
            self.pan += pos - self.drag
            self.drag = pos
            self.clamp_pan()
        elif self.stroke is not None:
            self.draw_to(pos)
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton:
            self.drag = None
        if self.stroke is not None and self.button == event.button():
            if self.pixel(event.localPos()) != self.previous:
                self.draw_to(event.localPos())
            self.finish()

    def leaveEvent(self, event):
        self.cursor_pos = None
        self.update()

    def focusOutEvent(self, event):
        self.finish()
        super().focusOutEvent(event)

    def finish(self):
        self.drag = None
        if self.stroke is not None:
            self.anchor, self.last_value = self.previous, self.value
            before, self.stroke = self.stroke, None
            if not np.array_equal(self.mask, before):
                self.strokes += 1
                self.remember(before)
        if self.peek:
            self.peek = False
            self.refresh()

    def remember(self, before):
        self.past.append(before)
        del self.past[:-max(1, min(50, (64 << 20) // self.mask.nbytes))]
        self.future.clear()
        self.changed.emit()

    def undo(self, redo=False):
        self.finish()
        self.anchor = None
        src, dst = (self.future, self.past) if redo else (self.past, self.future)
        if src:
            dst.append(self.mask)
            self.mask = src.pop()
            self.undos += int(not redo)
            self.refresh()
            self.changed.emit()

    def reset(self):
        self.finish()
        self.anchor = None
        if not np.array_equal(self.mask, self.initial):
            before, self.mask = self.mask, self.initial.copy()
            self.remember(before)
            self.refresh()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space and not event.isAutoRepeat() and self.stroke is None:
            self.peek = True
            self.refresh()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self.peek = False
            self.refresh()
        else:
            super().keyReleaseEvent(event)


class BrushEditor(QtW.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.canvas = canvas = MaskCanvas()
        layout = QtW.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        bar = QtW.QHBoxLayout()
        layout.addLayout(bar)
        layout.addWidget(canvas, 1)

        def button(name, action, key=None):
            btn = QtW.QPushButton(name)
            btn.setAutoDefault(False)
            btn.clicked.connect(lambda: action())
            btn.setFocusPolicy(Qt.NoFocus)
            bar.addWidget(btn)
            if key:
                QtW.QShortcut(QtG.QKeySequence(key), self, activated=action)
            return btn

        self.add = button("Add (A)", lambda: self.mode("add"), "A")
        self.erase = button("Erase (E)", lambda: self.mode("erase"), "E")
        self.bucket = button("Bucket (B)", lambda: self.mode("bucket"), "B")
        for btn in (self.add, self.erase, self.bucket):
            btn.setCheckable(True)
            btn.setStyleSheet("QPushButton:checked {background: #155865; color: white; border-radius: 3px;}")
        self.undo = button("Undo", canvas.undo, "Ctrl+Z")
        self.redo = button("Redo", lambda: canvas.undo(True), "Ctrl+Y")
        QtW.QShortcut(QtG.QKeySequence("Ctrl+Shift+Z"), self, activated=lambda: canvas.undo(True))
        self.reset = button("Reset", canvas.reset)
        button("Fit", canvas.fit, "0")
        self.view = QtW.QComboBox()
        self.view.addItems(["Overlay", "Original", "Mask"])
        self.view.currentIndexChanged.connect(self.set_view)
        bar.addWidget(self.view)
        sliders = QtW.QHBoxLayout()
        layout.addLayout(sliders)
        self.size_text = QtW.QLabel()
        self.size_text.setMinimumWidth(94)
        sliders.addWidget(self.size_text)
        self.radius = QtW.QSlider(Qt.Horizontal)
        self.radius.setRange(0, 40)
        self.radius.valueChanged.connect(self.set_radius)
        self.radius.setValue(canvas.radius)
        sliders.addWidget(self.radius, 1)
        self.tolerance = QtW.QSlider(Qt.Horizontal)
        self.tolerance.setRange(0, 50)
        self.tolerance.setValue(canvas.tolerance)
        self.tolerance.valueChanged.connect(self.set_tolerance)
        sliders.addWidget(self.tolerance, 1)
        sliders.addWidget(QtW.QLabel("Tint"))
        tint = QtW.QSlider(Qt.Horizontal)
        tint.setRange(5, 90)
        tint.setValue(canvas.opacity)
        tint.valueChanged.connect(self.set_opacity)
        sliders.addWidget(tint, 1)
        for key, step in (("[", -1), ("]", 1)):
            QtW.QShortcut(QtG.QKeySequence(key), self,
                          activated=lambda step=step: self.adjust_tool(step))
        self.hint = QtW.QLabel()
        self.hint.setAlignment(Qt.AlignCenter)
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        self.mode("add")
        canvas.changed.connect(self.sync)

    def load(self, bgr, mask):
        self.canvas.load(bgr, mask)
        self.radius.setMaximum(max(40, mask.shape[1] // 6))
        self.view.setCurrentIndex(0)
        self.mode("add")
        self.sync()
        self.canvas.setFocus()

    def mode(self, tool):
        self.canvas.finish()
        self.add.setChecked(tool == "add")
        self.erase.setChecked(tool == "erase")
        self.canvas.erase = tool == "erase"
        bucket = tool == "bucket"
        self.bucket.setChecked(bucket)
        self.canvas.bucket = bucket
        self.radius.setVisible(not bucket)
        self.tolerance.setVisible(bucket)
        if bucket:
            self.set_tolerance(self.canvas.tolerance)
            help_text = "Yellow · left click to add    Pink · right click to erase    [ ] tolerance"
        else:
            self.set_radius(self.canvas.radius)
            help_text = "Right drag erases    ·    Shift-click joins strokes    ·    [ ] size"
        self.hint.setText(help_text + "\nWheel to zoom    ·    Middle drag to pan    ·    Hold Space to view the photo")
        self.canvas.update()

    def adjust_tool(self, step):
        slider = self.tolerance if self.canvas.bucket else self.radius
        slider.setValue(slider.value() + step)

    def set_tolerance(self, value):
        self.size_text.setText(f"Tolerance {value}")
        self.canvas.tolerance = value
        self.canvas.update()

    def set_view(self, index):
        self.canvas.finish()
        self.canvas.view = index
        self.canvas.refresh()
        self.canvas.setFocus()

    def set_radius(self, value):
        self.size_text.setText(f"Brush {value * 2 + 1} px")
        self.canvas.radius = value
        self.canvas.update()

    def set_opacity(self, value):
        self.canvas.opacity = value
        self.canvas.refresh()

    def sync(self):
        self.undo.setEnabled(bool(self.canvas.past))
        self.redo.setEnabled(bool(self.canvas.future))
        self.reset.setEnabled(not np.array_equal(self.canvas.mask, self.canvas.initial))
