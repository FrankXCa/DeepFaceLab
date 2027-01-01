"""Review loose aligned JPGs without changing them until explicit acceptance."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import pickle
import sqlite3
import struct
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from core import pathex
from DFLIMG import DFLJPG
from facelib import FaceType, LandmarksProcessor
from samplelib.PackedFaceset import packed_faceset_filename


@dataclass(frozen=True)
class Item:
    name: str
    status: str
    sha: bytes = b""
    protection: str = ""
    proposal: int = 0
    backup: int = 0
    method: str = ""
    note: str = ""
    lip_pixels: int = 0
    focus: tuple = ()
    applied: bool = False

    @property
    def lips(self):
        return self.lip_pixels > 0


def summary(items):
    counts = Counter(item.status for item in items)
    totals = "   ".join(f"{name.title()} {counts[name]}" for name in
                        ("new", "protected", "unsupported", "accepted", "skipped", "failed"))
    return f"{totals}   Pending {counts['ready'] + counts['review']} ({counts['review']} need review)"


def _decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)


def _png(mask):
    ok, png = cv2.imencode(".png", (mask * 255).astype(np.uint8))
    if not ok:
        raise ValueError("Unable to encode the proposal.")
    return png.tobytes()


def _face(name, raw):
    face = DFLJPG.load(name, loader_func=lambda _: raw)
    if face is None or not face.has_data() or "landmarks" not in face.get_dict():
        raise ValueError("Use aligned DFL JPG files with embedded landmarks.")
    if FaceType.fromString(face.get_face_type()) == FaceType.MARK_ONLY:
        raise ValueError("Extract aligned faces before generating masks.")
    points = face.get_landmarks()
    if (not face.shape or face.shape[0] != face.shape[1] or points.shape != (68, 2)
            or not np.isfinite(points).all()):
        raise ValueError("Expected a square alignment with 68 valid landmarks.")
    return face


def _pixels(raw):
    img = _decode(raw)
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("Could not decode a color face.")
    return img


def _target(face, img):
    """Match the full-face target in SampleProcessor, including the hull fallback."""
    if not face.has_xseg_mask():
        return LandmarksProcessor.get_image_hull_mask(
            img.shape, face.get_landmarks(), eyebrows_expand_mod=face.get_eyebrows_expand_mod()
        )[:, :, 0]
    return _resize(face.get_xseg_mask(), img)


def _resize(mask, img):
    h, w = img.shape[:2]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(mask.reshape(h, w), 0, 1)


def _assess(face, img, scores, binary, parts=None):
    """Separate required review from optional filters. Never fill a suspected occlusion."""
    area = binary.mean()
    points = face.get_landmarks()
    hull = LandmarksProcessor.get_image_hull_mask(img.shape, points)[:, :, 0] > 0
    predicted = _resize(binary, img) >= .5
    overlap = np.count_nonzero(hull & predicted)
    distance = cv2.distanceTransform(hull.astype(np.uint8), cv2.DIST_L2, 3)
    core = distance > np.sqrt(hull.sum()) * .06
    gap = core.any() and predicted[core].mean() < .85
    focus = []
    for start, end, part in ((36, 42, "eye"), (42, 48, "eye"), (48, 60, "mouth")):
        region = np.zeros(hull.shape, np.uint8)
        cv2.fillConvexPoly(region, cv2.convexHull(np.rint(points[start:end]).astype(np.int32)), 1)
        if part not in focus and region.any() and predicted[region != 0].mean() < .5:
            focus.append(part)

    hint = ""
    if not 0.05 <= area <= 0.9:
        hint = "Unusual mask area."
    elif overlap < 0.4 * max(hull.sum(), area * hull.size):
        hint = "Low overlap with facial landmarks."
    elif focus:
        hint = f"Check the {focus[0]} region for gaps or occlusion."
    elif np.count_nonzero((scores > .35) & (scores < .65)) > .04 * binary.sum():
        hint = "Check uncertain mask edges."
    elif overlap < .75 * predicted.sum() or gap:
        hint = "Check the boundary and possible occlusion."

    if parts is not None:
        # A fingertip can touch only the cheek. Keep the inset for the natural hairline.
        inside = cv2.resize(core.astype(np.uint8), binary.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        for name in ("glasses frame", "glasses", "hand", "hair", "beard"):
            if not parts[name].any() or (name == "glasses" and "glasses frame" in focus):
                continue
            region = inside
            if name == "hand":
                region = cv2.resize(hull.astype(np.uint8), binary.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
            minimum = max(8, np.count_nonzero(region) * (.01 if name == "beard" else .001))
            if np.count_nonzero(parts[name] & region) >= minimum:
                focus.append(name)
    if gap and not focus:
        focus.append("interior gap")
    return hint, tuple(focus)


def _metadata(face):
    return pickle.dumps({k: v for k, v in face.get_dict().items() if k != "xseg_mask"})


def _encode(face, mask):
    face.set_xseg_mask(mask)
    if not np.array_equal(face.get_xseg_mask()[:, :, 0], mask):
        raise ValueError("Mask compression changes pixels. Try a smaller mask.")
    try:
        return face.dump(preserve_none=True)
    except struct.error as error:
        raise ValueError("Mask and metadata exceed the JPEG APP15 limit. Try a smaller mask.") from error


class Folder:
    """Open one instance per job. Originals and proposals stay beside the faceset."""

    def __init__(self, path):
        self.path = Path(path).absolute()
        self._check_folder()
        self.store = self.path.with_name(f".{self.path.name}.mask-review.sqlite3")
        self.db = sqlite3.connect(self.store) if self.store.is_file() else None
        self.has_details = self.db is not None and self._has_details()

    def _has_details(self):
        return any(row[1] == "focus" for row in self.db.execute("PRAGMA table_info(proposals)"))

    def _ensure_details(self):
        """Migrate older review folders on the first write, never during a scan."""
        if self.has_details:
            return
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if not self._has_details():
                self.db.execute("ALTER TABLE proposals ADD COLUMN lips BLOB")
                self.db.execute("ALTER TABLE proposals ADD COLUMN lip_pixels INTEGER DEFAULT 0")
                self.db.execute("ALTER TABLE proposals ADD COLUMN focus TEXT DEFAULT ''")
                self.db.execute("ALTER TABLE originals ADD COLUMN focus TEXT DEFAULT ''")
        self.has_details = True

    def _check_folder(self):
        if not self.path.is_dir():
            raise ValueError("Choose a folder containing extracted, aligned faces.")
        pack = self.path / packed_faceset_filename
        if pack.exists():
            raise ValueError(f"Found {pack.name}. Unpack a separate working copy first. "
                             "Keep any loose images separate from the pack.")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if self.db is not None:
            self.db.close()

    def _open_store(self):
        if self.db is None:
            self.db = sqlite3.connect(self.store)
            # Append per-face transactions while keeping durable commits for undo.
            self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS proposals (
                id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE, source BLOB,
                png BLOB, method TEXT, note TEXT, skipped INTEGER DEFAULT 0,
                lips BLOB, lip_pixels INTEGER DEFAULT 0, focus TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS originals (
                id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, applied BLOB, source BLOB, original BLOB,
                focus TEXT DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS by_face ON originals(name, applied);
        """)

    def scan(self):
        for path in pathex.get_image_paths(self.path, return_Path_class=True):
            yield self.inspect(path.name)

    def inspect(self, name):
        path = self.path / name
        if path.parent != self.path or path.suffix != ".jpg" or path.is_symlink():
            return Item(name, "unsupported", note="Use loose, aligned .jpg files.")
        try:
            raw = path.read_bytes()
            face = _face(name, raw)
            protected = []
            if face.get_seg_ie_polys().has_polys():
                protected.append("manual labels")
            applied = face.has_xseg_mask()
            if applied:
                protected.append("applied mask")
        except OSError as error:
            return Item(name, "failed", note=str(error))
        except Exception as error:
            return Item(name, "unsupported", note=str(error))
        digest = sha256(raw).digest()
        backup = 0
        focus = ""
        draft = None
        if self.db is not None:
            column = "focus" if self.has_details else "''"
            row = self.db.execute(f"SELECT id, {column} FROM originals WHERE name=? AND applied=? "
                                  "ORDER BY id DESC LIMIT 1", (name, digest)).fetchone()
            if row:
                backup, focus = row
            details = "lip_pixels, focus" if self.has_details else "0, ''"
            draft = self.db.execute(f"SELECT id, method, note, skipped, {details} FROM proposals "
                                    "WHERE name=? AND source=?", (name, digest)).fetchone()
        protection = " and ".join(protected)
        if draft:
            key, method, note, skipped, lips, focus = draft
            status = "skipped" if skipped else ("review" if note or protected else "ready")
            return Item(name, status, digest, protection, key, backup, method, note, lips,
                        tuple(focus.split(",")) if focus else (), applied=applied)
        status = "accepted" if backup else ("protected" if protected else "new")
        return Item(name, status, digest, protection, backup=backup,
                    focus=tuple(focus.split(",")) if focus else (), applied=applied)

    def _read(self, item):
        self._check_folder()
        path = self.path / item.name
        if path.parent != self.path or path.is_symlink() or not item.sha:
            raise ValueError("Select a supported face first.")
        raw = path.read_bytes()
        if sha256(raw).digest() != item.sha:
            raise ValueError("Face changed. Refresh the list and review it again.")
        return raw

    def _proposal(self, item):
        if self.db is None:
            raise ValueError("Review data unavailable. Refresh the list.")
        row = self.db.execute("SELECT png FROM proposals WHERE id=? AND name=? AND source=?",
                              (item.proposal, item.name, item.sha)).fetchone()
        if not row:
            raise ValueError("Proposal changed. Refresh the list and review it again.")
        mask = _decode(row[0])
        if mask is None or mask.ndim != 2 or mask.shape[0] != mask.shape[1]:
            raise ValueError("Damaged proposal. Generate it again.")
        return mask.astype(np.float32) / 255

    def _check_proposal(self, item):
        # Another window may have changed the proposal without touching the face.
        row = self.db.execute("SELECT id, skipped FROM proposals WHERE name=? AND source=?",
                              (item.name, item.sha)).fetchone()
        if (row or (0, False)) != (item.proposal, item.status == "skipped"):
            raise ValueError("Proposal changed. Refresh the list and review it again.")

    def preview(self, item):
        raw = self._read(item)
        img = _pixels(raw)
        current = _target(_face(item.name, raw), img)
        proposed = _resize(self._proposal(item), img) if item.proposal else None
        return img, current, proposed

    def lip_preview(self, item):
        """The proposal holds the current choice. Keep the reversible change separately."""
        img = _pixels(self._read(item))
        mask = self._proposal(item)
        if not item.lips or item.status not in ("ready", "review"):
            raise ValueError("Select one pending lip suggestion.")
        self._check_proposal(item)
        row = self.db.execute("SELECT lips FROM proposals WHERE id=?", (item.proposal,)).fetchone()
        delta = _decode(row[0]) if row and row[0] else None
        if delta is None or delta.shape != mask.shape or cv2.countNonZero(delta) != item.lip_pixels:
            raise ValueError("Damaged lip suggestion. Generate it again.")
        region = delta > 0
        if mask[region].min() != mask[region].max():
            raise ValueError("Lip suggestion no longer matches the proposal. Generate it again.")
        base, repaired = mask.copy(), mask.copy()
        base[region], repaired[region] = 0, 1
        return img, base, repaired, bool(mask[region].all())

    def choose_lips(self, item, include):
        _, base, repaired, active = self.lip_preview(item)
        if active != include:
            face = _face(item.name, self._read(item))
            note = item.note or "Review your lip repair choice before applying."
            self._store(item, face, repaired if include else base, item.method, note, repaired - base, item.focus)

    def brush_input(self, item, *, labels=False):
        """Edit at the mask's native resolution. Polygon coordinates belong to the JPG."""
        raw = self._read(item)
        img = _pixels(raw)
        mask, source = self._brush_base(item, _face(item.name, raw), img, labels)
        return img, mask, source

    def _brush_base(self, item, face, img, labels):
        if labels:
            polygons = face.get_seg_ie_polys()
            if not polygons.has_polys():
                raise ValueError("No manual polygons on this face.")
            raster = np.zeros((*img.shape[:2], 1), np.float32)
            polygons.overlay_mask(raster)
            return raster[:, :, 0], "Manual labels"
        if item.proposal:
            return self._proposal(item), item.method.removeprefix("Brush / ")
        if face.has_xseg_mask():
            mask = face.get_xseg_mask()
            if mask.shape[0] != mask.shape[1] or mask.shape[2] != 1:
                raise ValueError("Expected a square, single-channel applied mask.")
            return mask[:, :, 0], "Applied mask"
        return _target(face, img), "Landmarks"

    def save_edit(self, item, mask, *, labels=False):
        raw = self._read(item)
        face = _face(item.name, raw)
        base, source = self._brush_base(item, face, _pixels(raw), labels)
        if (mask.shape != base.shape or not np.isfinite(mask).all()
                or not 0 <= mask.min() < .5 <= mask.max() <= 1):
            raise ValueError("Keep a face region and some background at the original mask size.")
        self._store(item, face, mask, "Brush / " + source, "Review the edited mask before applying.",
                    focus=() if labels else item.focus)

    def generate(self, item, predict, *, single=False, regenerate=False):
        """Save a proposal and report whether its mask differs from a readable previous draft."""
        if not (single or regenerate) and item.status != "new":
            raise ValueError("Use Regenerate or select a single face to replace an existing draft.")
        raw = self._read(item)
        face = _face(item.name, raw)
        img = _pixels(raw)
        mask, note, *details = predict(face, img)
        if mask.ndim != 2 or mask.shape[0] != mask.shape[1] or not np.isfinite(mask).all():
            raise ValueError("Expected a square, finite mask.")
        binary = (mask >= 0.5).astype(np.float32)
        area = binary.mean()
        if area == 0 or area == 1:
            raise ValueError("No usable foreground. Review the face or try another method.")
        lips, parts = details if details else (None, None)
        hint, focus = _assess(face, img, mask, binary, parts)
        changed = None
        if item.proposal:
            try:
                previous = self._proposal(item)
            except (ValueError, cv2.error):
                # Regeneration can replace a damaged draft. _store still checks its identity.
                pass
            else:
                changed = not np.array_equal(previous, binary)
        self._store(item, face, binary, predict.label, f"{hint} {note}".strip(), lips, focus,
                    skipped=regenerate and item.status == "skipped")
        return changed

    def _store(self, item, face, mask, method, note, lips=None, focus=(), *, skipped=False):
        _encode(face, mask)
        png = _png(mask)
        delta = _png(lips) if lips is not None else None
        count = int(np.count_nonzero(lips)) if lips is not None else 0
        self._read(item)
        if self.db is None:
            self._open_store()
        self._ensure_details()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self._check_proposal(item)
            self.db.execute("INSERT OR REPLACE INTO proposals"
                            "(name, source, png, method, note, lips, lip_pixels, focus, skipped) "
                            "VALUES(?,?,?,?,?,?,?,?,?)", (item.name, item.sha, png, method, note, delta, count,
                                                         ",".join(focus), skipped))

    def skip(self, item, skipped=True):
        self._read(item)
        if self.db is None or not item.proposal:
            raise ValueError("Proposal unavailable. Refresh the list.")
        with self.db:
            if not self.db.execute("UPDATE proposals SET skipped=? WHERE id=? AND name=? AND source=?",
                                   (skipped, item.proposal, item.name, item.sha)).rowcount:
                raise ValueError("Proposal changed. Refresh the list.")

    def _publish(self, item, data, verify, *, original=None):
        # Close the handle before rereading or replacing on Windows.
        tmp = NamedTemporaryFile(dir=self.path, suffix=".tmp", delete=False)
        staged = Path(tmp.name)
        backup = None
        try:
            with tmp:
                tmp.write(data)
                tmp.flush()
                os.fsync(tmp.fileno())
            saved = staged.read_bytes()
            if saved != data:
                raise OSError("Staged file did not match. No replacement made.")
            verify(saved)
            if original is not None:
                # A stopped process must never leave an applied file without its original.
                self._ensure_details()
                with self.db:
                    backup = self.db.execute(
                        "INSERT INTO originals(name, applied, source, original, focus) VALUES(?,?,?,?,?)",
                        (item.name, sha256(data).digest(), item.sha, original, ",".join(item.focus))
                    ).lastrowid
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                self._check_proposal(item)
                if item.proposal:
                    self.db.execute("DELETE FROM proposals WHERE id=?", (item.proposal,))
                if original is None:
                    if not self.db.execute("DELETE FROM originals WHERE id=?", (item.backup,)).rowcount:
                        raise ValueError("Original changed. Refresh the list.")
                self._read(item)
                os.replace(staged, self.path / item.name)
        finally:
            if staged.exists():
                staged.unlink()
                if backup is not None:
                    with self.db:
                        self.db.execute("DELETE FROM originals WHERE id=?", (backup,))

    def accept(self, item, *, single=False, include_review=False):
        if item.status != "ready" and not (item.status == "review" and (single or include_review)):
            raise ValueError("Apply pending drafts individually or confirm Apply all drafts.")
        raw = self._read(item)
        face = _face(item.name, raw)
        meta = _metadata(face)
        mask = self._proposal(item)
        data = _encode(face, mask)
        if data == raw:
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                self._check_proposal(item)
                self.db.execute("DELETE FROM proposals WHERE id=?", (item.proposal,))
            return

        def verify(saved):
            check = _face(item.name, saved)
            if (_metadata(check) != meta or not np.array_equal(_pixels(raw), _pixels(saved))
                    or not np.array_equal(mask, check.get_xseg_mask()[:, :, 0])):
                raise ValueError("Reopened face, metadata or mask did not match.")

        self._publish(item, data, verify, original=raw)

    def undo(self, item):
        self._read(item)
        if not item.backup or self.db is None:
            raise ValueError("No matching original for this face.")
        row = self.db.execute("SELECT source, original FROM originals WHERE id=? AND name=? AND applied=?",
                              (item.backup, item.name, item.sha)).fetchone()
        if not row:
            raise ValueError("Original unavailable. Refresh the list.")

        def verify(saved):
            if sha256(saved).digest() != row[0]:
                raise ValueError("Original is damaged. No replacement made.")

        self._publish(item, row[1], verify)
