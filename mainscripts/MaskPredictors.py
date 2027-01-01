"""Prediction only. Load optional models on demand, never during folder scans."""

from hashlib import sha256
from pathlib import Path
import sys

import cv2
import numpy as np

from facelib import FaceType, LandmarksProcessor
from . import MaskSetup


EXTRAS = MaskSetup.ROOT
RESOURCES = EXTRAS.parent


class GrabCut:
    label = "GrabCut"

    def __call__(self, face, img):
        hull = LandmarksProcessor.get_image_hull_mask(img.shape, face.get_landmarks(),
                                                       eyebrows_expand_mod=face.get_eyebrows_expand_mod())
        core = cv2.resize(hull, (256, 256), interpolation=cv2.INTER_NEAREST).astype(np.uint8)
        inner = cv2.erode(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (39, 39)))
        outer = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
        if not inner.any() or outer.all():
            raise ValueError("No reliable foreground or background. Try another method.")
        seeds = np.full(core.shape, cv2.GC_BGD, np.uint8)
        seeds[outer > 0] = cv2.GC_PR_BGD
        seeds[core > 0] = cv2.GC_PR_FGD
        seeds[inner > 0] = cv2.GC_FGD
        cv2.setRNGSeed(184)
        cv2.grabCut(cv2.resize(img, (256, 256)), seeds, None, np.zeros((1, 65)), np.zeros((1, 65)),
                    2, cv2.GC_INIT_WITH_MASK)
        return (seeds == cv2.GC_FGD) | (seeds == cv2.GC_PR_FGD), ""


class XSeg:
    def __init__(self, weights, crop):
        from facelib import XSegNet
        from .XSegUtil import XSEG_MODEL_REQUIRED_FILE

        if weights.name != XSEG_MODEL_REQUIRED_FILE:
            raise ValueError(f"Choose {XSEG_MODEL_REQUIRED_FILE} from a trusted XSeg model.")
        self.crop = crop
        self.label = "XSeg / " + ("match input" if crop is None else FaceType.toString(crop))
        self.net = XSegNet(name="XSeg", load_weights=True, weights_file_root=weights.parent,
                           data_format="NHWC", raise_on_no_model_files=True)

    def __call__(self, face, img):
        from .XSegUtil import predict_mask

        if self.crop is not None and self.crop != FaceType.fromString(face.get_face_type()):
            pts = face.get_source_landmarks()
            if pts.shape != (68, 2) or not np.isfinite(pts).all():
                raise ValueError("Missing source landmarks for this crop. Use a matching model.")
        return predict_mask(face, img, self.net, self.crop).squeeze(), ""


class Selfie:
    label = "SelfieMulticlass"

    def __init__(self, weights):
        if sha256(weights.read_bytes()).hexdigest() != MaskSetup.sources()["selfie"]["sha256"]:
            raise ValueError("Choose the 256-pixel SelfieMulticlass model documented in the guide.")
        from ai_edge_litert.interpreter import Interpreter

        self.net = Interpreter(model_path=str(weights), num_threads=1)
        self.net.allocate_tensors()
        self.input = self.net.get_input_details()[0]["index"]
        self.output = self.net.get_output_details()[0]["index"]

    def __call__(self, face, img):
        rgb = cv2.resize(img, (256, 256))[:, :, ::-1].astype(np.float32)
        self.net.set_tensor(self.input, np.ascontiguousarray(rgb[None] * (1 / 127.5) - 1))
        self.net.invoke()
        logits = self.net.get_tensor(self.output)[0]
        if not np.isfinite(logits).all():
            raise ValueError("Invalid scores. Check the input image.")
        return logits.argmax(axis=-1) == 3, ""


def _lip_window(points, size):
    """Map the outer lip contour from the aligned JPG into the 256-pixel mask."""
    lips = np.float32(points[48:60]) * (256 / size)
    width = np.linalg.norm(lips[6] - lips[0])
    region = np.zeros((256, 256), np.uint8)
    if not 1 <= width < 256 or not ((lips >= 0) & (lips < 256)).all():
        return region > 0
    hull = cv2.convexHull(np.int32(np.rint(lips)))
    if cv2.contourArea(hull) == 0:
        return region > 0
    cv2.fillConvexPoly(region, hull, 1)
    diameter = 2 * round(float(width) / 8) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    return cv2.dilate(region, kernel) > 0


class Combined:
    def __init__(self, selfie, sam, xseg=None):
        self.selfie, self.sam, self.xseg = selfie, sam, xseg
        self.label = "Selfie + SAM 3.1" + (" + XSeg (whole face)" if xseg is not None else "")

    def __call__(self, face, img):
        draft, _ = self.selfie(face, img)
        parts, note = self.sam.parts(img)
        mouth, skin = parts["mouth"], parts["face"]
        if self.xseg is not None:
            scores, _ = self.xseg(face, img)
            if not np.isfinite(scores).all():
                raise ValueError("Invalid XSeg scores. Check the image and model.")
            support = skin | mouth | parts["eyes"] if skin.any() else skin
            draft = (scores >= 0.5) & (draft | support)

        # Whole glasses are for review only. Exclude frames to keep eyes behind clear lenses.
        blocked = parts["hair"] | parts["hand"] | parts["glasses frame"] | (parts["beard"] & ~mouth)
        base = draft & ~blocked
        window = _lip_window(face.get_landmarks(), img.shape[1])
        additions = window & (skin | mouth) & ~blocked & ~base
        return base, note, additions if additions.any() else None, parts


def load(method, weights=None, crop=None, gpu=False, *, selfie_weights=None, xseg_weights=None):
    if method == "grabcut":
        return GrabCut()
    if method not in ("xseg", "sam31", "selfie", "combined"):
        raise ValueError("Unknown mask method.")
    if method == "combined":
        if not selfie_weights or not Path(selfie_weights).is_file():
            raise ValueError("Choose the SelfieMulticlass .tflite file.")
        if xseg_weights is not None and not Path(xseg_weights).is_file():
            raise ValueError("Choose XSeg_256.npy or turn off XSeg.")
    if not weights or not Path(weights).is_file():
        if method == "combined":
            raise ValueError("Choose the SAM 3.1 .safetensors file.")
        raise ValueError("Choose a local model file. See doc/guides/AUTO_MASKS.md for setup.")
    weights = Path(weights)
    if method in ("xseg", "sam31", "combined"):
        from core.leras import nn

        config = nn.DeviceConfig.BestGPU() if gpu else nn.DeviceConfig.CPU()
        if gpu and config.cpu_only:
            raise ValueError("No GPU available. Choose CPU or start with a GPU runtime.")
        nn.initialize(config, data_format="NHWC")
        if method == "xseg":
            return XSeg(weights, crop)

    paths = MaskSetup.package_paths(method)
    # A previous Selfie run may have added the old flat packages directory.
    # Give the current runtime's TorchVision build priority over that fallback.
    fallback = str(paths[-1])
    for directory in paths:
        if directory.is_dir() and str(directory) not in sys.path:
            index = sys.path.index(fallback) if fallback in sys.path else len(sys.path)
            sys.path.insert(index, str(directory))
    try:
        if method == "selfie":
            return Selfie(weights)
        from .MaskSAM import SAM31

        if method == "combined":
            selfie = Selfie(Path(selfie_weights))
            xseg = None
            prompts = ("face", "mouth")
            if xseg_weights is not None:
                xseg = XSeg(Path(xseg_weights), FaceType.WHOLE_FACE)
                prompts = SAM31.prompts
            sam = SAM31(EXTRAS / "ComfyUI", weights, nn.device, prompts=prompts + SAM31.objects)
            return Combined(selfie, sam, xseg)
        return SAM31(EXTRAS / "ComfyUI", weights, nn.device)
    except ImportError as error:
        raise ValueError(f"Missing optional mask dependencies ({error.name}). "
                         "Choose Set up or see doc/guides/AUTO_MASKS.md.") from error
