"""Review pre-training masks for one aligned folder."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
import sys

import cv2
import numpy as np
from core.leras import nn
from PyQt5 import QtCore as QtC, QtGui as QtG, QtWidgets as QtW

from facelib import FaceType
from . import MaskPredictors, MaskSetup
from .MaskBrush import BrushEditor
from .MaskReview import Folder


class Job(QtC.QThread):
    progress = QtC.pyqtSignal(int, str, str)
    setup_progress = QtC.pyqtSignal(int, str)

    def __init__(self, folder, action, items, options, steps=(), *, regenerate=False):
        super().__init__()
        self.folder, self.action, self.items = folder, action, items
        self.options = options
        self.steps = steps
        self.regenerate = regenerate
        self.results = []
        self.error = ""
        self.stopped = False

    def run(self):
        try:
            if self.steps:
                try:
                    MaskSetup.install(self.steps, self.setup_progress.emit, self.isInterruptionRequested)
                except InterruptedError:
                    self.stopped = True
                    return
                if self.action == "setup":
                    return
                self.setup_progress.emit(100, "Loading the selected models…")
            with Folder(self.folder) as folder:
                if self.action == "generate":
                    if self.isInterruptionRequested():
                        self.stopped = True
                        return
                    predictor = MaskPredictors.load(**self.options)
                rows = folder.scan() if self.action == "scan" else self.items
                for i, item in enumerate(rows):
                    if self.isInterruptionRequested():
                        self.stopped = True
                        break
                    outcome = ""
                    if self.action != "scan":
                        try:
                            if self.action == "generate":
                                changed = folder.generate(item, predictor, single=len(self.items) == 1,
                                                          regenerate=self.regenerate)
                                if changed is None:
                                    outcome = "Replaced" if item.proposal else "New draft"
                                else:
                                    outcome = "Changed" if changed else "Same mask"
                            elif self.action in ("accept", "apply_all"):
                                folder.accept(item, single=len(self.items) == 1,
                                              include_review=self.action == "apply_all")
                            elif self.action == "skip":
                                folder.skip(item, skipped=item.status != "skipped")
                            elif self.action == "undo":
                                folder.undo(item)
                            item = folder.inspect(item.name)
                        except Exception as error:
                            item = replace(item, status="failed", note=str(error))
                            outcome = "Failed"
                    self.results.append(item)
                    if self.action != "scan" or i % 100 == 0:
                        self.progress.emit(i + 1, item.name, outcome)
        except Exception as error:
            self.error = str(error) or type(error).__name__


class Image(QtW.QLabel):
    def __init__(self):
        super().__init__()
        self.source = None
        self.setAlignment(QtC.Qt.AlignCenter)
        self.setWordWrap(True)
        self.setMinimumSize(112, 112)
        self.setSizePolicy(QtW.QSizePolicy.Ignored, QtW.QSizePolicy.Ignored)
        self.setStyleSheet("background: #18222b; color: #cbd5df; border-radius: 5px")

    def display(self, bgr=None, placeholder=""):
        self.source = None
        self.setText(placeholder)
        if bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w, _ = rgb.shape
            self.source = QtG.QPixmap.fromImage(QtG.QImage(rgb.data, w, h, rgb.strides[0],
                                                           QtG.QImage.Format_RGB888))
            self._fit()

    def _fit(self):
        if self.source is not None:
            self.setPixmap(self.source.scaled(self.size(), QtC.Qt.KeepAspectRatio, QtC.Qt.SmoothTransformation))

    def resizeEvent(self, event):
        self._fit()
        super().resizeEvent(event)


def _render(img, mask, raw):
    if raw:
        return cv2.cvtColor(np.rint(255 * mask).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    overlay = (img * (0.25 + 0.75 * mask[..., None])).astype(np.uint8)
    contours, _ = cv2.findContours((mask > .5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(overlay, contours, -1, (194, 237, 62), 1, cv2.LINE_AA)


def _button(title, callback):
    button = QtW.QPushButton(title)
    button.clicked.connect(callback)
    return button


class SetupDialog(QtW.QDialog):
    def __init__(self, parent, steps, generate):
        super().__init__(parent)
        self.setWindowTitle("Set up automatic masks")
        layout = QtW.QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        total = sum(step.size for step in steps if not step.local)
        title = f"Download {self.size(total)}" if total else "Copy selected models"
        heading = QtW.QLabel(title)
        heading.setStyleSheet("font-size: 18px; font-weight: bold")
        layout.addWidget(heading)
        table = QtW.QGridLayout()
        for row, step in enumerate(steps):
            table.setRowMinimumHeight(row, self.fontMetrics().height() + 2)
            table.addWidget(QtW.QLabel(step.title), row, 0)
            table.addWidget(QtW.QLabel("Copy" if step.local else "Download"), row, 1)
            table.addWidget(QtW.QLabel(self.size(step.size)), row, 2, QtC.Qt.AlignRight)
        table.setColumnStretch(0, 1)
        table.setHorizontalSpacing(24)
        layout.addLayout(table)
        note = QtW.QLabel("Files stay under resources/auto_mask in this project. "
                          "Setup does not upload photos or modify the runtime.")
        note.setWordWrap(True)
        note.setMinimumWidth(456)
        layout.addWidget(note)
        keys = {key for step in steps for key in step.keys}
        links = []
        if keys.intersection(("selfie", *MaskSetup.LITE)):
            links.append('<a href="https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter">'
                         'Google Selfie model</a>')
        if keys.difference(("selfie", *MaskSetup.LITE)):
            links.extend(('<a href="https://huggingface.co/Comfy-Org/sam3.1">SAM 3.1 weights</a>',
                          '<a href="https://github.com/facebookresearch/sam3/blob/8a0d491a3db545df8ef4a72893a01dbb5de8a33d/LICENSE">SAM license</a>',
                          '<a href="https://github.com/Comfy-Org/ComfyUI/blob/0df3a9ad36e5b8edd36cda568a3a2475a9b3f7fd/LICENSE">ComfyUI license</a>'))
        terms = QtW.QLabel("Review the terms before continuing.<br>" + " · ".join(links))
        terms.setOpenExternalLinks(True)
        terms.setWordWrap(True)
        layout.addWidget(terms)
        if any(step.local for step in steps):
            hint = QtW.QLabel("Only exact copies of the supported models are imported. "
                              "Your original files stay in place.")
            hint.setWordWrap(True)
            layout.addWidget(hint)
        elif keys.intersection(MaskSetup.MODELS):
            hint = QtW.QLabel("Already have the models? Choose Cancel, then Browse to select local files.")
            hint.setWordWrap(True)
            layout.addWidget(hint)
        buttons = QtW.QHBoxLayout()
        buttons.addStretch()
        cancel = _button("Cancel", self.reject)
        cancel.setDefault(True)
        buttons.addWidget(cancel)
        self.proceed = _button("Set up and generate" if generate else "Set up", self.accept)
        self.proceed.setObjectName("primary")
        self.proceed.setAutoDefault(False)
        buttons.addWidget(self.proceed)
        layout.addLayout(buttons)

    @staticmethod
    def size(n):
        if n >= 10**9:
            return f"{n / 10**9:.2f} GB"
        return f"{n / 10**6:.1f} MB" if n >= 10**6 else f"{n / 1000:.0f} KB"


class EditMask(QtW.QDialog):
    def __init__(self, parent, item, labels, img, mask, source):
        super().__init__(parent)
        self.item, self.labels = item, labels
        self.setWindowTitle(f"Brush  |  {item.name}")
        self.resize(800, 760)
        layout = QtW.QVBoxLayout(self)
        title = QtW.QLabel(f"{source}   ·   {mask.shape[1]} × {mask.shape[0]}   ·   Green marks the included region.")
        title.setTextFormat(QtC.Qt.PlainText)
        title.setWordWrap(True)
        layout.addWidget(title)
        self.editor = BrushEditor()
        self.editor.load(img, mask)
        layout.addWidget(self.editor, 1)
        row = QtW.QHBoxLayout()
        hint = "Replaces the pending proposal." if item.proposal else "Creates a proposal."
        info = QtW.QLabel(hint + " The JPG and manual labels stay unchanged.")
        info.setWordWrap(True)
        row.addWidget(info, 1)
        self.cancel = _button("Cancel", self.reject)
        self.save = _button("Save proposal", self._save)
        self.save.setObjectName("primary")
        for btn in (self.cancel, self.save):
            btn.setAutoDefault(False)
            row.addWidget(btn)
        layout.addLayout(row)
        size = self.screen().availableGeometry().size() - QtC.QSize(48, 86)
        self.resize(self.size().boundedTo(size))

    def _save(self):
        canvas = self.editor.canvas
        canvas.finish()
        try:
            with Folder(self.parent().path) as folder:
                folder.save_edit(self.item, canvas.mask, labels=self.labels)
                self.result_item = folder.inspect(self.item.name)
        except Exception as error:
            QtW.QMessageBox.warning(self, "Cannot save proposal", str(error))
            return
        self.accept()

    def reject(self):
        self.editor.canvas.finish()
        if self.editor.reset.isEnabled() and QtW.QMessageBox.question(
                self, "Discard edits?", "Discard your unsaved brush strokes?",
                QtW.QMessageBox.Yes | QtW.QMessageBox.No, QtW.QMessageBox.No) != QtW.QMessageBox.Yes:
            return
        super().reject()


class LipPreview(QtW.QDialog):
    def __init__(self, parent, item, img, base, repaired, active):
        super().__init__(parent)
        self.setWindowTitle(f"Lip repair  |  {item.name}")
        self.resize(810, 360)
        layout = QtW.QVBoxLayout(self)
        changed = repaired > base
        y, x = np.where(changed)
        size = len(base)
        span = min(size, max(80, int(np.ptp(x)) + 24, int(np.ptp(y)) + 24))
        left, top = [int(np.clip((p.min() + p.max() - span) // 2, 0, size - span)) for p in (x, y)]
        crop = np.s_[top:top + span, left:left + span]
        if len(img) < size:
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
        scale = len(img) / size
        photo = img[round(top * scale):round((top + span) * scale),
                    round(left * scale):round((left + span) * scale)]
        shape = photo.shape[1::-1]
        before = _render(photo, cv2.resize(base[crop], shape, interpolation=cv2.INTER_NEAREST), False)
        after = _render(photo, cv2.resize(repaired[crop], shape, interpolation=cv2.INTER_NEAREST), False)
        addition = cv2.resize(changed[crop].astype(np.uint8), shape, interpolation=cv2.INTER_NEAREST)
        after[addition > 0] = (46, 193, 255)
        label = QtW.QLabel(f"Gold marks {len(x)} proposed pixels. Check for fingers, hair or other objects.")
        label.setWordWrap(True)
        layout.addWidget(label)
        images = QtW.QHBoxLayout()
        for title, bgr in (("Original", photo), ("Draft", before), ("With repair", after)):
            column = QtW.QVBoxLayout()
            title = QtW.QLabel(title)
            title.setAlignment(QtC.Qt.AlignCenter)
            column.addWidget(title)
            view = Image()
            view.display(bgr)
            column.addWidget(view, 1)
            images.addLayout(column)
        layout.addLayout(images, 1)
        row = QtW.QHBoxLayout()
        state = "With repair" if active else "Draft"
        hint = QtW.QLabel(f"{state} selected. Only Apply changes the JPG.")
        hint.setWordWrap(True)
        row.addWidget(hint, 1)
        self.cancel = _button("Cancel", self.reject)
        self.change = _button("Remove repair" if active else "Use repair", self.accept)
        self.change.setObjectName("primary")
        for button in (self.cancel, self.change):
            button.setAutoDefault(False)
            row.addWidget(button)
        layout.addLayout(row)


class RegenerateDialog(QtW.QDialog):
    def __init__(self, parent, method, items):
        super().__init__(parent)
        self.setWindowTitle("Regenerate proposed masks")
        self.resize(470, 280)
        layout = QtW.QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addWidget(QtW.QLabel(f"<b>Entire folder · {method}</b>"))
        unapplied = [item for item in items if not item.applied]
        self.pending = QtW.QRadioButton(f"Unapplied only ({len(unapplied)}) · Skip JPGs with a saved mask")
        self.every = QtW.QRadioButton(f"All faces ({len(items)}) · Include JPGs with a saved mask")
        self.pending.setEnabled(bool(unapplied))
        self.pending.setChecked(bool(unapplied))
        self.every.setChecked(not unapplied)
        layout.addWidget(self.pending)
        layout.addWidget(self.every)
        impact = QtW.QLabel()
        impact.setWordWrap(True)
        layout.addWidget(impact)

        def update_scope():
            self.items = items if self.every.isChecked() else unapplied
            drafts = sum(bool(item.proposal) for item in self.items)
            hidden = sum(not parent._matches(item) for item in self.items)
            text = f"Update Proposed mask for {len(self.items)} of {len(items)} supported faces."
            if hidden:
                text += f" This includes {hidden} outside the current filter."
            if drafts:
                text += (f" This replaces {drafts} existing drafts, including any brush or lip edits. "
                         "Draft replacement cannot be undone.")
            impact.setText(text)

        self.every.toggled.connect(update_scope)
        update_scope()
        note = QtW.QLabel("Current mask stays unchanged until you apply a draft. "
                          "Both options include new faces and keep manual labels. Skipped faces stay skipped.")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch()
        buttons = QtW.QHBoxLayout()
        buttons.addStretch()
        cancel = _button("Cancel", self.reject)
        cancel.setDefault(True)
        buttons.addWidget(cancel)
        self.generate = _button("Regenerate", self.accept)
        buttons.addWidget(self.generate)
        layout.addLayout(buttons)


class ApplyAllDialog(QtW.QDialog):
    def __init__(self, parent, items):
        super().__init__(parent)
        self.setWindowTitle("Apply all drafts")
        self.resize(460, 250)
        layout = QtW.QVBoxLayout(self)
        layout.setSpacing(10)
        count = len(items)
        review = sum(row.status == "review" for row in items)
        layout.addWidget(QtW.QLabel(f"<b>Entire folder · {count - review} Batch ready + {review} Check first</b>"))
        scope = ["Write the proposed masks to the aligned JPGs. Skipped faces and manual labels stay unchanged."]
        hidden = sum(not parent._matches(row) for row in items)
        if hidden:
            scope.append(f"This includes {hidden} outside the current filter.")
        replacements = sum(row.applied for row in items)
        if replacements:
            scope.append(f"This replaces saved masks in {replacements} of {count} JPGs.")
        flagged = sum(bool(row.focus) for row in items)
        if flagged:
            scope.append(f"Possible occlusions in {flagged} of {count}.")
        if any(row.lips for row in items):
            scope.append("Unused lip repair options will be discarded.")
        details = QtW.QLabel("\n".join(scope))
        details.setWordWrap(True)
        layout.addWidget(details)
        layout.addStretch()
        note = QtW.QLabel("Stop training and editing first. Originals are saved for undo.")
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QtW.QHBoxLayout()
        buttons.addStretch()
        cancel = _button("Cancel", self.reject)
        cancel.setDefault(True)
        buttons.addWidget(cancel)
        self.apply = _button("Apply 1 mask" if count == 1 else f"Apply {count} masks", self.accept)
        self.apply.setAutoDefault(False)
        self.apply.setObjectName("primary")
        buttons.addWidget(self.apply)
        layout.addLayout(buttons)


class Review(QtW.QWidget):
    GPU_METHODS = ("sam31", "xseg", "combined")
    STATUS = {"new": "New", "ready": "Batch ready", "review": "Check first",
              "protected": "Protected", "accepted": "Applied", "skipped": "Skipped",
              "failed": "Failed", "unsupported": "Unsupported"}
    GENERATION = {
        "Queued": ("Queued", "Waiting for this face's generation result."),
        "New draft": ("Done · New", "Created a draft for a face that had no pending proposal."),
        "Changed": ("Done · Changed", "The new mask pixels differ from the previous draft."),
        "Same mask": ("Done", "Generation finished. The mask pixels match the previous draft."),
        "Replaced": ("Done · Replaced", "Replaced an unreadable draft. Its pixels could not be compared."),
        "Failed": ("Failed", "Generation failed. Select the face for details."),
        "Not run": ("—", "This face was outside the selected scope or generation ended before reaching it. "
                         "Any applied mask stays in use."),
    }
    FOLDER_ACTIONS = {"all": "Generate new", "regenerate": "Regenerate…",
                      "ready": "Apply ready", "apply_all": "Apply all drafts", "restore": "Undo all"}

    def __init__(self, path):
        super().__init__()
        self.path, self.rows, self.job = Path(path), {}, None
        self.last_run = None
        self.nodes = {}
        self.setWindowTitle(f"Auto masks  |  {self.path.parent.name} / {self.path.name}")
        self.resize(1160, 660)
        self.setStyleSheet("""
            QPushButton, QComboBox, QLineEdit { padding: 5px; }
            QTreeWidget::item { padding: 4px; }
            QFrame#folderActions { border: 1px solid palette(mid); border-radius: 4px; }
            QPushButton#primary { padding: 6px 10px; }
            QPushButton#primary:enabled { background: #076454; color: white; border-radius: 3px; }
            QPushButton#primary:hover { background: #075446; }
        """)
        outer = QtW.QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(10)
        self.inputs = QtW.QWidget()
        controls = QtW.QVBoxLayout(self.inputs)
        controls.setContentsMargins(0, 0, 0, 0)
        settings = QtW.QHBoxLayout()
        controls.addLayout(settings)
        self.method = QtW.QComboBox()
        for name, value in (("Selfie + SAM 3.1", "combined"), ("XSeg 256", "xseg"),
                            ("SAM 3.1 · optional", "sam31"), ("Selfie · optional", "selfie"),
                            ("GrabCut · no model", "grabcut")):
            self.method.addItem(name, value)
        self.device = QtW.QComboBox()
        self.device.addItems(["CPU", "GPU"])
        if nn.DeviceConfig.BestGPU().cpu_only:
            self.device.model().item(1).setEnabled(False)
        else:
            self.device.setCurrentIndex(1)
        self.crop = QtW.QComboBox()
        for title, ft in (("Match input", None), ("Whole face", FaceType.WHOLE_FACE), ("Full face", FaceType.FULL),
                          ("Mid full", FaceType.MID_FULL), ("Half face", FaceType.HALF), ("Head", FaceType.HEAD)):
            self.crop.addItem(title, ft)
        self.weights = QtW.QLineEdit()
        self.browse = _button("Browse…", lambda: self._browse(self._model_key(), self.weights))
        self.setup = _button("Set up…", lambda: self._run("setup"))
        self.setup.setToolTip("Install missing components and copy selected standard models into this project.")
        local_model = self.path.parent.parent / "model" / "XSeg_256.npy"
        self.model_paths = {"xseg": str(local_model) if local_model.is_file() else ""}
        self._find_models()
        self.weights.textChanged.connect(lambda s: self.model_paths.update({self._model_key(): s}))
        self.method.currentIndexChanged.connect(self._settings)
        self.crop_label = QtW.QLabel("Model crop")
        self.sam_label = QtW.QLabel("SAM 3.1")
        for widget in (QtW.QLabel("Method"), self.method, self.device, self.crop_label,
                       self.crop, self.sam_label, self.weights, self.browse, self.setup):
            settings.addWidget(widget, 1 if widget == self.weights else 0)
        self.combination = QtW.QWidget()
        controls.addWidget(self.combination)
        extras = QtW.QHBoxLayout(self.combination)
        extras.setContentsMargins(0, 0, 0, 0)
        self.selfie = QtW.QLineEdit()
        self.selfie.setPlaceholderText("Browse for Selfie .tflite or download on first use")
        self.selfie.textChanged.connect(lambda s: self.model_paths.update(selfie=s))
        self.use_xseg = QtW.QCheckBox("Use XSeg")
        self.use_xseg.setToolTip("Optional. Use a trusted pretrained 256-pixel Whole Face model.")
        self.xseg = QtW.QLineEdit()
        self.xseg.setPlaceholderText("Optional Whole Face XSeg_256.npy")
        generic = MaskPredictors.RESOURCES / "xseg_generic_model" / "XSeg_256.npy"
        if generic.is_file():
            self.xseg.setText(str(generic))
        for label, field, key in ((QtW.QLabel("Selfie"), self.selfie, "selfie"),
                                  (self.use_xseg, self.xseg, "xseg")):
            browse = _button("Browse…", lambda checked, k=key, f=field: self._browse(k, f))
            extras.addWidget(label)
            extras.addWidget(field, 1)
            extras.addWidget(browse)
            if key == "xseg":
                for widget in (field, browse):
                    widget.setEnabled(False)
                    self.use_xseg.toggled.connect(widget.setEnabled)
        self._settings()
        outer.addWidget(self.inputs)
        folder_row = QtW.QHBoxLayout()
        self.counts = QtW.QLabel()
        self.counts.setWordWrap(True)
        folder_row.addWidget(self.counts, 1)
        self.open_folder = _button("Open folder", self._open_folder)
        self.open_folder.setToolTip(str(self.path))
        folder_row.addWidget(self.open_folder)
        outer.addLayout(folder_row)
        body = QtW.QHBoxLayout()
        outer.addLayout(body, 1)
        left = QtW.QVBoxLayout()
        body.addLayout(left, 3)
        filters = QtW.QHBoxLayout()
        self.filter = QtW.QComboBox()
        self.filter.addItem("All faces")
        for status, title in self.STATUS.items():
            self.filter.addItem(title, status)
        self.filter.addItem("Possible occlusions", "occlusions")
        self.filter.addItem("Eyes / glasses", ("eye", "glasses frame", "glasses"))
        self.filter.addItem("Hands", ("hand",))
        self.filter.addItem("Hair / beard", ("hair", "beard"))
        self.filter.addItem("Mouth gaps", ("mouth",))
        self.filter.addItem("Lip suggestions", "lips")
        self.filter.currentIndexChanged.connect(self._filter)
        filters.addWidget(self.filter, 1)
        self.refresh = _button("Refresh", lambda: self._run("scan"))
        filters.addWidget(self.refresh)
        left.addLayout(filters)
        self.list = QtW.QTreeWidget()
        self.list.setHeaderLabels(["File", "Status", "Generation"])
        self.list.headerItem().setToolTip(1, "Apply ready skips Check first. Apply all drafts includes both groups.")
        self.list.headerItem().setToolTip(2, "Results of the latest draft generation. See Status for applied masks.")
        self.list.setMinimumWidth(360)
        light = self.list.palette().base().color().lightness() > 127
        self.status_colors = {
            "ready": QtG.QColor("#076454" if light else "#6be0ba"),
            "review": QtG.QColor("#8a4800" if light else "#ffbf75"),
            "failed": QtG.QColor("#b22a31" if light else "#ff9494"),
        }
        self.list.setRootIsDecorated(False)
        self.list.setUniformRowHeights(True)
        self.list.setSelectionMode(QtW.QAbstractItemView.ExtendedSelection)
        self.list.header().setStretchLastSection(False)
        self.list.header().setSectionResizeMode(0, QtW.QHeaderView.Stretch)
        self.list.header().setSectionResizeMode(1, QtW.QHeaderView.ResizeToContents)
        self.list.header().setSectionResizeMode(2, QtW.QHeaderView.ResizeToContents)
        self.list.itemSelectionChanged.connect(self._preview)
        self.list.currentItemChanged.connect(self._preview)
        left.addWidget(self.list, 1)
        folder_actions = QtW.QFrame()
        folder_actions.setObjectName("folderActions")
        left.addWidget(folder_actions)
        batch = QtW.QGridLayout(folder_actions)
        batch.setContentsMargins(8, 6, 8, 8)
        batch.setSpacing(6)
        batch.addWidget(QtW.QLabel("<b>Entire folder</b>"), 0, 0, 1, 2)
        self.folder_hint = QtW.QLabel()
        self.folder_hint.setWordWrap(True)
        batch.addWidget(self.folder_hint, 1, 0, 1, 2)
        right = QtW.QVBoxLayout()
        body.addLayout(right, 7)
        heading = QtW.QHBoxLayout()
        self.caption = QtW.QLabel()
        self.caption.setTextFormat(QtC.Qt.PlainText)
        self.caption.setWordWrap(True)
        self.raw = QtW.QCheckBox("Masks only")
        self.raw.toggled.connect(self._preview)
        heading.addWidget(self.caption, 1)
        self.brush = _button("Brush…", lambda: self._edit(False))
        self.lips = _button("Lip repair…", self._lips)
        self.lips.setToolTip("Compare a local addition before using it in the proposal.")
        self.labels = _button("From labels…", lambda: self._edit(True))
        self.brush.setToolTip("Edit the proposal, applied mask or landmark outline for one face.")
        self.labels.setToolTip("Preview manual include and exclude polygons as a new mask.")
        heading.addWidget(self.lips)
        heading.addWidget(self.brush)
        heading.addWidget(self.labels)
        heading.addWidget(self.raw)
        right.addLayout(heading)
        images = QtW.QHBoxLayout()
        self.views, self.details = [], []
        for title in ("Aligned face", "Current mask", "Proposed mask"):
            column = QtW.QVBoxLayout()
            label = QtW.QLabel(title)
            label.setStyleSheet("font-weight: bold")
            label.setAlignment(QtC.Qt.AlignCenter)
            column.addWidget(label)
            detail = QtW.QLabel()
            detail.setAlignment(QtC.Qt.AlignCenter)
            self.details.append(detail)
            column.addWidget(detail)
            view = Image()
            self.views.append(view)
            column.addWidget(view, 1)
            images.addLayout(column)
        right.addLayout(images, 1)
        self.note = QtW.QLabel()
        self.note.setTextFormat(QtC.Qt.PlainText)
        self.note.setWordWrap(True)
        self.note.setMinimumHeight(42)
        right.addWidget(self.note)
        self.buttons = {}

        def action(key, title=None):
            button = _button(title or self.FOLDER_ACTIONS[key], lambda: self._action(key))
            if key in ("accept", "ready"):
                button.setObjectName("primary")
            self.buttons[key] = button
            return button

        batch.addWidget(action("all"), 2, 0)
        batch.addWidget(action("regenerate"), 2, 1)
        batch.addWidget(action("ready"), 3, 0)
        batch.addWidget(action("apply_all"), 3, 1)
        batch.addWidget(action("restore"), 4, 0, 1, 2)
        selection = QtW.QHBoxLayout()
        right.addLayout(selection)
        selection.addWidget(action("generate", "Generate selected"))
        selection.addWidget(action("skip", "Skip"))
        selection.addStretch()
        selection.addWidget(action("accept", "Apply selected"))
        selection.addWidget(action("undo", "Undo selected"))
        self.buttons["all"].setToolTip("Generate drafts for all New faces, including those hidden by filters.")
        self.buttons["regenerate"].setToolTip("Compare methods on all faces or just those without an applied mask.")
        self.buttons["ready"].setToolTip("Apply only Batch ready drafts in the entire folder.")
        self.buttons["apply_all"].setToolTip("Include Batch ready and Check first drafts, even outside the filter. "
                                             "Skipped and failed faces are excluded.")
        self.buttons["restore"].setToolTip("Restore previous JPGs across the entire folder, even when filtered.")
        self.buttons["generate"].setToolTip("Select one face to regenerate a draft, or several for New faces only.")
        status = QtW.QHBoxLayout()
        self.status = QtW.QLabel()
        self.status.setTextFormat(QtC.Qt.PlainText)
        self.status.setWordWrap(True)
        self.bar = QtW.QProgressBar()
        self.bar.setMaximumWidth(165)
        self.stop = _button("Stop", self._stop)
        status.addWidget(self.status, 1)
        status.addWidget(self.bar)
        status.addWidget(self.stop)
        outer.addLayout(status)
        self._run("scan")

    def _open_folder(self):
        url = QtC.QUrl.fromLocalFile(str(self.path.absolute()))
        if not self.path.is_dir() or not QtG.QDesktopServices.openUrl(url):
            self.status.setText(f"Could not open the folder. Check the path and permissions.\n{self.path}")

    def _find_models(self):
        for key in MaskSetup.MODELS:
            path = MaskSetup.model_path(key)
            if not self.model_paths.get(key) and path.is_file():
                self.model_paths[key] = str(path)

    def _model_key(self):
        method = self.method.currentData()
        return "sam31" if method == "combined" else method

    def _settings(self):
        method = self.method.currentData()
        for widget in (self.crop, self.crop_label):
            widget.setVisible(method == "xseg")
        combined = method == "combined"
        self.combination.setVisible(combined)
        self.sam_label.setVisible(combined)
        self.device.setVisible(method in self.GPU_METHODS)
        self.device.setToolTip("SAM and optional XSeg use this device. Selfie runs on CPU." if combined else "")
        self.weights.setEnabled(method != "grabcut")
        self.browse.setEnabled(method != "grabcut")
        self.setup.setVisible(method in MaskSetup.METHODS)
        self.weights.setText(self.model_paths.get(self._model_key(), ""))
        self.selfie.setText(self.model_paths.get("selfie", ""))
        hint = {"grabcut": "Uses landmarks and image colors on CPU",
                "selfie": "Browse for Selfie .tflite or download on first use",
                "sam31": "Browse for SAM 3.1 .safetensors or download on first use"}
        self.weights.setPlaceholderText(hint.get(self._model_key(), "Select a trusted local model"))

    def _browse(self, method, field):
        filters = {"xseg": "XSeg (XSeg_256.npy)", "sam31": "SAM 3.1 (*.safetensors)",
                   "selfie": "SelfieMulticlass (*.tflite)"}
        path, _ = QtW.QFileDialog.getOpenFileName(self, "Select a trusted model", field.text(), filters[method])
        if path:
            field.setText(path)

    def _selected(self):
        return [self.rows[node.text(0)] for node in self.list.selectedItems() if node.text(0) in self.rows]

    def _matches(self, item):
        group = self.filter.currentData()
        if group is None:
            return True
        if group in self.STATUS:
            return item.status == group
        if item.status not in ("ready", "review", "accepted"):
            return False
        if group == "lips":
            return item.lips
        if group == "occlusions":
            return bool(item.focus)
        return any(part in item.focus for part in group)

    def _show_outcome(self, name):
        node = self.nodes.get(name)
        if node is not None:
            result = self.last_run.get(name, "Not run")
            label, hint = self.GENERATION[result]
            node.setText(2, label)
            node.setToolTip(2, hint)
            font = self.list.font()
            font.setBold(result in ("Changed", "Replaced", "Failed"))
            node.setFont(2, font)

    def _filter(self):
        selected = {item.name for item in self._selected()}
        current = self.list.currentItem()
        primary = current.text(0) if current else None
        self.list.blockSignals(True)
        self.nodes.clear()
        self.list.clear()
        self.list.setColumnHidden(2, self.last_run is None)
        rows = [item for item in self.rows.values() if self._matches(item)]
        by_lips = self.filter.currentData() == "lips"
        if by_lips:
            rows.sort(key=lambda item: -item.lip_pixels)
        counts = Counter(item.status for item in self.rows.values())
        totals = "    ".join(f"{label} {counts[key]}" for key, label in self.STATUS.items() if counts[key])
        self.counts.setText(f"Showing {len(rows)} of {len(self.rows)}    " + totals)
        for key, title in self.FOLDER_ACTIONS.items():
            count = len(self._targets(key, ()))
            if key != "regenerate":
                self.buttons[key].setText(f"{title} ({count})")
            self.buttons[key].setEnabled(count > 0)
        if counts["ready"] or counts["review"]:
            hint = f"All drafts = {counts['ready']} Batch ready + {counts['review']} Check first"
        elif self.buttons["all"].isEnabled():
            hint = "Generate new skips existing masks, drafts and manual labels."
        elif any(item.sha for item in self.rows.values()):
            hint = "No new faces. Use Regenerate to try another method."
        else:
            hint = "Add aligned JPGs and click Refresh to generate masks."
        self.folder_hint.setText(hint)
        for item in rows:
            title = self.STATUS[item.status]
            if item.lips and item.status in ("ready", "review"):
                title += f" · {item.lip_pixels} px" if by_lips else " · Lips"
            node = QtW.QTreeWidgetItem(self.list, [item.name, title])
            self.nodes[item.name] = node
            node.setToolTip(0, item.name)
            if item.status in self.status_colors:
                node.setForeground(1, self.status_colors[item.status])
            tips = []
            if item.status == "ready":
                tips.append("Included in both Apply ready and Apply all drafts.")
            elif item.status == "review":
                tips.append("Apply ready skips this draft. Apply all drafts includes it.")
            if item.note:
                tips.append(item.note)
            if item.focus:
                tips.append("Inspect " + ", ".join(item.focus))
            node.setToolTip(1, "\n".join(tips))
            if self.last_run is not None:
                self._show_outcome(item.name)
            if item.name in selected:
                node.setSelected(True)
        if primary in selected and primary in self.nodes:
            self.list.setCurrentItem(self.nodes[primary], 0, QtC.QItemSelectionModel.NoUpdate)
        elif not self.list.selectedItems() and self.list.topLevelItemCount():
            first = next((i for i in range(self.list.topLevelItemCount())
                          if self.rows[self.list.topLevelItem(i).text(0)].sha), 0)
            self.list.setCurrentItem(self.list.topLevelItem(first))
        self.list.blockSignals(False)
        self._preview()

    def _preview(self):
        if self.job:
            return
        selected = self._selected()
        node = self.list.currentItem()
        item = self.rows[node.text(0)] if node and node.isSelected() else next(iter(selected), None)
        self.caption.setText(f"{len(selected)} selected" + (f"   /   {item.name}" if item else ""))
        self.note.setText("Select aligned faces. Use Ctrl or Shift to choose several.")
        if not self.rows:
            self.caption.setText("No aligned faces yet")
            self.note.setText("Choose Open folder to add aligned DeepFaceLab JPGs, then click Refresh.")
        elif not self.list.topLevelItemCount():
            self.caption.setText("No matches")
            self.note.setText("Choose All faces to see the full folder.")
        for view, detail in zip(self.views, self.details):
            view.display()
            detail.clear()
        self.previewed = None
        if not self.rows:
            self.views[0].display(placeholder="1. Add faces\n\nCopy aligned .jpg files\nwith embedded landmarks.")
            self.views[1].display(placeholder="2. Check the current mask\n\nClick Refresh, then select\na face in the list.")
            self.views[2].display(placeholder="3. Preview a mask\n\nChoose a method and click\nGenerate selected.")
        if item:
            notes = [item.method]
            if item.protection:
                notes.append(f"Protected: {item.protection}. Manual labels are kept.")
            if item.note:
                notes.append(item.note)
            if item.focus:
                notes.append("Inspect " + ", ".join(item.focus) + ".")
            if item.sha:
                try:
                    with Folder(self.path) as folder:
                        img, before, after = folder.preview(item)
                    raw = self.raw.isChecked()
                    self.details[0].setText(f"{img.shape[1]} × {img.shape[0]} px")
                    self.details[1].setText("Saved in JPG" if item.applied else "From landmarks")
                    self.views[0].display(img)
                    self.views[1].display(_render(img, before, raw))
                    if after is None:
                        self.views[2].display(placeholder="No pending draft")
                    else:
                        self.details[2].setText("Matches current mask" if np.array_equal(before, after)
                                                else "Draft · Not applied")
                        self.views[2].display(_render(img, after, raw))
                        self.previewed = item
                        notes.append(f"Coverage {before.mean():.1%} → {after.mean():.1%}")
                        if item.status == "review":
                            notes.append("Check this face before using Apply selected or Apply all drafts.")
                        elif item.status == "ready":
                            notes.append("Included in both Apply ready and Apply all drafts.")
                except Exception as error:
                    notes.append(str(error))
            self.note.setText("   ".join(filter(None, notes)) or
                              "The current mask comes from landmarks. Generate a proposal to compare.")
        can_edit = len(selected) == 1 and bool(item.sha)
        self.lips.setEnabled(can_edit and item == self.previewed and item.lips
                             and item.status in ("ready", "review"))
        self.brush.setEnabled(can_edit)
        self.labels.setEnabled(can_edit and "manual labels" in item.protection)
        unskip = selected and all(row.status == "skipped" for row in selected)
        self.buttons["skip"].setText("Unskip" if unskip else "Skip")
        for key, button in self.buttons.items():
            if key not in self.FOLDER_ACTIONS:
                button.setEnabled(bool(self._targets(key, selected)))

    def _lips(self):
        item = self.previewed
        if self.job or not item or self._selected() != [item]:
            return
        try:
            with Folder(self.path) as folder:
                img, base, repaired, active = folder.lip_preview(item)
            dialog = LipPreview(self, item, img, base, repaired, active)
            result = dialog.exec_()
            dialog.deleteLater()
            if result == QtW.QDialog.Accepted:
                with Folder(self.path) as folder:
                    folder.choose_lips(item, not active)
                    self._saved(folder.inspect(item.name))
        except Exception as error:
            QtW.QMessageBox.warning(self, "Cannot update lip repair", str(error))

    def _edit(self, labels):
        selected = self._selected()
        if self.job or len(selected) != 1:
            return
        item = selected[0]
        try:
            with Folder(self.path) as folder:
                draft = folder.brush_input(item, labels=labels)
        except Exception as error:
            QtW.QMessageBox.warning(self, "Cannot open mask", str(error))
            return
        dialog = EditMask(self, item, labels, *draft)
        if dialog.exec_() == QtW.QDialog.Accepted:
            self._saved(dialog.result_item)
        dialog.deleteLater()

    def _saved(self, item):
        self.rows[item.name] = item
        if self._matches(item):
            self._filter()
        else:
            self.filter.setCurrentIndex(0)
        self.list.scrollToItem(self.list.selectedItems()[0])
        self.status.setText("Proposal saved. Check the preview and use Apply selected to update the JPG.")

    def _targets(self, key, selected):
        pool = self.rows.values() if key in self.FOLDER_ACTIONS else selected
        if key == "regenerate":
            return [item for item in pool if item.sha and item.status != "failed"]
        if key == "generate" and len(selected) == 1:
            return [item for item in selected if item.sha]
        if key in ("all", "generate"):
            return [item for item in pool if item.status == "new"]
        if key == "accept" and len(selected) == 1:
            return [item for item in selected if item == self.previewed and item.status in ("ready", "review")]
        if key in ("ready", "accept"):
            return [item for item in pool if item.status == "ready"]
        if key == "skip" and all(item.status == "skipped" for item in pool):
            return pool
        if key in ("apply_all", "skip"):
            return [item for item in pool if item.status in ("ready", "review")]
        return [item for item in pool if item.backup]

    def _action(self, key):
        selected = self._selected()
        items = self._targets(key, selected)
        if not items or self.job:
            return
        if key == "regenerate":
            method = self.method.currentText()
            if self.method.currentData() == "combined" and self.use_xseg.isChecked():
                method += " + XSeg"
            dialog = RegenerateDialog(self, method, items)
            confirmed = dialog.exec_() == QtW.QDialog.Accepted
            dialog.deleteLater()
            if confirmed:
                self._run("generate", dialog.items, regenerate=True)
            return
        if key == "apply_all":
            dialog = ApplyAllDialog(self, items)
            confirmed = dialog.exec_() == QtW.QDialog.Accepted
            dialog.deleteLater()
            if confirmed:
                self._run("apply_all", items)
            return
        action = {"all": "generate", "ready": "accept", "restore": "undo"}.get(key, key)
        count = len(items)
        item = items[0]
        message = ""
        if action == "generate" and count == 1 and (item.protection or item.proposal):
            message = (f"Generate a new proposal for {item.name}?\n"
                       "This replaces any pending proposal. The JPG and labels stay unchanged.")
        if action == "accept":
            if count == 1 and item.status == "review":
                message = (f"Apply the reviewed mask to {item.name}?\n"
                           "This replaces any applied mask. Manual polygons stay unchanged.")
            else:
                message = (f"Apply the proposed mask to {item.name}?" if count == 1
                           else f"Write all {count} Batch ready masks to their JPGs?")
                message += "\nFaces marked Check first are excluded."
            flagged = sum(bool(row.focus) for row in items)
            if flagged:
                message += f"\nPossible occlusions in {flagged} of {count}."
            if any(row.lips for row in items):
                message += "\nMasks are applied as shown. Unused lip repair options will be discarded."
            message += "\nStop training and editing first. Originals are saved for undo."
        if action == "undo":
            message = (f"Restore {count} face(s) to their previous version?\n"
                       "Pending proposals for those versions will be discarded. Stop training and editing first.")
        if key in ("ready", "restore") and self.filter.currentIndex():
            hidden = sum(not self._matches(row) for row in items)
            if hidden:
                message += f"\nThis includes {hidden} outside the current filter."
        if message and QtW.QMessageBox.question(self, "Auto masks", message,
                                               QtW.QMessageBox.Yes | QtW.QMessageBox.No,
                                               QtW.QMessageBox.No) != QtW.QMessageBox.Yes:
            return
        self._run(action, items)

    def _setup_steps(self, action):
        method = self.method.currentData()
        if (action == "generate" and method == "combined" and self.use_xseg.isChecked()
                and not Path(self.xseg.text().strip()).is_file()):
            self.status.setText("Choose XSeg_256.npy or turn off Use XSeg.")
            return None
        self._find_models()
        self._settings()
        selected = {key: value.strip() for key, value in self.model_paths.items()}
        try:
            steps = MaskSetup.plan(method, selected, copy=action == "setup")
        except (OSError, ValueError) as error:
            self.status.setText(str(error))
            return None
        if steps:
            dialog = SetupDialog(self, steps, action == "generate")
            confirmed = dialog.exec_() == QtW.QDialog.Accepted
            dialog.deleteLater()
            if not confirmed:
                return None
        elif action == "setup":
            self.status.setText("The selected components are already available. No download needed.")
            return None
        return steps

    def _run(self, action, items=(), *, regenerate=False):
        method = self.method.currentData()
        steps = ()
        if action in ("setup", "generate") and method in MaskSetup.METHODS:
            steps = self._setup_steps(action)
            if steps is None:
                return
        options = dict(method=method, weights=self.weights.text().strip(),
                       gpu=method in self.GPU_METHODS and self.device.currentIndex() == 1,
                       crop=self.crop.currentData())
        if method == "combined":
            options["selfie_weights"] = self.selfie.text().strip()
            if self.use_xseg.isChecked():
                options["xseg_weights"] = self.xseg.text().strip()
        for step in steps:
            if step.keys[0] in MaskSetup.MODELS:
                key = "selfie_weights" if method == "combined" and step.keys[0] == "selfie" else "weights"
                options[key] = str(step.dest)
        self.job = Job(self.path, action, items, options, steps, regenerate=regenerate)
        if action == "generate":
            self.last_run = {item.name: "Queued" for item in items}
            self.list.setColumnHidden(2, False)
            for name in self.nodes:
                self._show_outcome(name)
        for widget in (self.inputs, self.refresh, self.filter, self.list, self.raw, self.lips, self.brush, self.labels,
                       *self.buttons.values()):
            widget.setEnabled(False)
        self.stop.setEnabled(action != "scan")
        self.bar.setRange(0, 100 if steps else len(items))
        self.bar.setValue(0)
        self.bar.show()
        self.status.setText({"setup": "Preparing setup…", "scan": "Reading aligned faces…",
                             "generate": "Preparing proposals…",
                             "accept": "Applying masks…", "apply_all": "Applying all drafts…",
                             "undo": "Restoring originals…",
                             "skip": "Updating selection…"}[action])
        self.job.progress.connect(self._progress)
        self.job.setup_progress.connect(self._setup_progress)
        self.job.finished.connect(self._finish)
        self.job.start()

    def _setup_progress(self, percent, text):
        if self.job and not self.job.isInterruptionRequested():
            self.bar.setValue(percent)
            self.status.setText(text)

    def _progress(self, count, name, outcome):
        if not self.job:
            return
        if self.job.steps:
            self.bar.setRange(0, len(self.job.items))
        self.bar.setValue(count)
        if self.job.action == "generate":
            self.last_run[name] = outcome
            self._show_outcome(name)
        if not self.job.isInterruptionRequested():
            total = f" of {len(self.job.items)}" if self.job.items else ""
            self.status.setText(f"Processed {count}{total}   /   {name}")

    def _stop(self):
        if self.job:
            self.job.requestInterruption()
            self.stop.setEnabled(False)
            self.status.setText("Stopping…" if self.job.steps else "Stopping after the current face…")

    def _finish(self):
        job, self.job = self.job, None
        job.wait()
        if job.steps:
            for step in job.steps:
                key = step.keys[0]
                if key in MaskSetup.MODELS and step.dest.is_file():
                    self.model_paths[key] = str(step.dest)
            self._settings()
        if job.action == "scan":
            self.last_run = None
            # After the first extraction, select a usable face instead of a leftover plain photo.
            if not any(row.sha for row in self.rows.values()):
                self.list.clearSelection()
            self.rows.clear()
        if job.action == "generate":
            self.last_run = {name: result for name, result in self.last_run.items() if result != "Queued"}
        self.rows.update((item.name, item) for item in job.results)
        for widget in (self.inputs, self.refresh, self.filter, self.list, self.raw):
            widget.setEnabled(True)
        self.stop.setEnabled(False)
        self.bar.hide()
        self._filter()
        message = f"Processed {len(job.results)}."
        if job.action == "setup":
            message = "Setup complete. Select a face and choose Generate selected."
        if job.action == "generate":
            counts = Counter(self.last_run.values())
            total = len(self.last_run) - counts["Failed"]
            verb = "Regenerated" if job.regenerate else "Generated"
            device = "GPU" if job.options["gpu"] else "CPU"
            message = f"{verb} {total} of {len(job.items)} ({device})."
            if counts["Changed"] or counts["Same mask"]:
                message += (f" Compared with previous drafts, {counts['Changed']} changed "
                            f"and {counts['Same mask']} stayed the same.")
            if counts["New draft"]:
                message += f" {counts['New draft']} had no previous draft."
            message += " Current mask stays unchanged until you apply a draft."
        if job.action in ("accept", "apply_all"):
            applied = sum(item.status != "failed" for item in job.results)
            remaining = sum(row.status == "review" for row in self.rows.values())
            message = ("Mask applied." if applied == len(job.items) == 1
                       else f"Applied {applied} of {len(job.items)}.")
            if remaining:
                message += f" {remaining} flagged for review. Use Apply selected or Apply all drafts."
        if job.action == "undo":
            restored = sum(item.status != "failed" for item in job.results)
            message = ("Original restored." if restored == len(job.items) == 1
                       else f"Restored {restored} of {len(job.items)} originals.")
        if job.action == "scan":
            message = "Generate proposals or edit one face with Brush. Only Apply or Undo changes aligned files."
            if not self.rows or all(row.status == "unsupported" for row in self.rows.values()):
                side = self.path.parent.name
                menu = {"data_src": 4, "data_dst": 5}.get(side)
                if menu and self.path.name == "aligned":
                    message = (f"For ordinary photos or frames, place them in {side}, close this window "
                               f"and choose {menu} → 1 in the main menu to extract faces.")
                else:
                    message = "Use extracted DeepFaceLab .jpg files with embedded landmarks."
            if any(row.focus and row.status in ("ready", "review", "accepted") for row in self.rows.values()):
                message += " Filter by Possible occlusions to check flagged areas."
            if any(row.lips and row.status in ("ready", "review") for row in self.rows.values()):
                message += " Choose Lip suggestions for the largest repairs first."
        if job.stopped:
            if job.steps and not job.results:
                message = "Stopped. Completed components are kept. Choose Set up to retry."
            else:
                message = f"Stopped after {len(job.results)}. Completed changes are saved."
        if any(item.status == "failed" for item in job.results):
            message += " Select Failed for details. Refresh to retry."
        self.status.setText(job.error.splitlines()[0][:220] if job.error else message)
        self.status.setToolTip(job.error)
        job.deleteLater()

    def closeEvent(self, event):
        if self.job:
            self._stop()
            event.ignore()
        else:
            event.accept()


def start(path):
    QtW.QApplication.setAttribute(QtC.Qt.AA_EnableHighDpiScaling)
    app = QtW.QApplication(sys.argv)
    window = Review(path)
    window.show()
    return app.exec_()
