"""Model loading, preprocessing, prediction and Grad-CAM. Shared by the FastAPI backend and the webcam client."""
import base64
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from torchvision import models as tv_models

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "docs" / "results"  # test-set results written by the notebooks
MODEL_NAMES = ["mobilenet_v2", "efficientnet_b0", "resnet50", "densenet121", "convnext_tiny"]
QUANTIZED = "quantized"  # the int8 ONNX file made by notebook 06
TITLES = {"mobilenet_v2": "MobileNetV2", "efficientnet_b0": "EfficientNetB0", "resnet50": "ResNet50",
          "densenet121": "DenseNet121", "convnext_tiny": "ConvNeXt-Tiny"}

# Grad-CAM reads the same layer as the notebooks: the output of the last convolutional stage.
CAM_LAYERS = {
    "mobilenet_v2": lambda net: net.features[-1],
    "efficientnet_b0": lambda net: net.features[-1],
    "resnet50": lambda net: net.layer4,
    "densenet121": lambda net: net.features,
    "convnext_tiny": lambda net: net.features[-1],
}

# Where each class goes when the waste is sorted.
RECYCLING_BIN = {
    "battery": "Hazardous waste (battery collection point)",
    "biological": "Organic waste / compost",
    "brown-glass": "Glass recycling (brown)",
    "cardboard": "Paper and cardboard recycling",
    "clothes": "Textile reuse",
    "green-glass": "Glass recycling (green)",
    "metal": "Metal recycling",
    "paper": "Paper and cardboard recycling",
    "plastic": "Plastic recycling",
    "shoes": "Textile reuse",
    "trash": "General waste (not recyclable)",
    "white-glass": "Glass recycling (clear)",
}

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def preprocess(image_bgr: np.ndarray) -> np.ndarray:
    """Same steps as in the notebooks: resize, CLAHE, centre crop, ImageNet normalisation."""
    interpolation = cv2.INTER_AREA if min(image_bgr.shape[:2]) > 256 else cv2.INTER_LINEAR
    lab = cv2.cvtColor(cv2.resize(image_bgr, (256, 256), interpolation=interpolation), cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)[16:240, 16:240].astype(np.float32) / 255
    return ((rgb - MEAN) / STD).transpose(2, 0, 1)[None]


class TorchModel:
    """A trained PyTorch model. Supports Grad-CAM."""
    gradcam = True

    def __init__(self, path: Path, name: str, num_classes: int):
        self.net = tv_models.get_model(name, weights=None, num_classes=num_classes)
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.net.eval()
        self.cam_layer = CAM_LAYERS[name](self.net)
        # size in memory at 32 bits, computed as in the notebooks (weights and batch-norm statistics)
        self.size_mb = sum(t.numel() * t.element_size() for t in self.net.state_dict().values()) / 1e6

    def __call__(self, x: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return self.net(torch.from_numpy(x)).numpy()[0]

    def heat_map(self, x: np.ndarray, class_index: int) -> np.ndarray:
        """Grad-CAM, written the same way as in the notebooks. Returns the small map in [0, 1]."""
        stored = {}

        def keep_maps(module, inputs, output):
            stored["maps"] = output
            return output.clone()  # protects the stored maps from in-place layers that follow

        handle = self.cam_layer.register_forward_hook(keep_maps)
        try:
            with torch.enable_grad():
                logits = self.net(torch.from_numpy(x).requires_grad_(True))
        finally:
            handle.remove()
        gradients = torch.autograd.grad(logits[0, class_index], stored["maps"])[0]
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * stored["maps"]).sum(1))[0].detach().numpy()
        return cam / (cam.max() + 1e-8)


class OnnxModel:
    """The quantized ONNX model. ONNX Runtime gives no gradients, so no Grad-CAM."""
    gradcam = False

    def __init__(self, path: Path):
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.size_mb = path.stat().st_size / 1e6

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: x})[0][0]


def heat_map_png(cam: np.ndarray, height: int, width: int, max_side: int = 448) -> str:
    """Grad-CAM as a base64 PNG with the proportions of the uploaded photo, ready to lay over it.

    The model only sees the centre crop (224 of 256 pixels after resizing), so the strip around it is
    left dark and half transparent instead of being coloured."""
    scale = min(1.0, max_side / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    square = np.zeros((256, 256), np.float32)
    square[16:240, 16:240] = cv2.resize(cam, (224, 224))
    seen = np.zeros((256, 256), np.uint8)
    seen[16:240, 16:240] = 1
    heat = cv2.resize(square, size, interpolation=cv2.INTER_LINEAR)
    seen = cv2.resize(seen, size, interpolation=cv2.INTER_NEAREST).astype(bool)
    colour = cv2.applyColorMap((np.clip(heat, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)  # same map as the notebooks
    colour[~seen] = 0
    alpha = np.where(seen, 255, 150).astype(np.uint8)
    ok, png = cv2.imencode(".png", np.dstack([colour, alpha]))
    return base64.b64encode(png.tobytes()).decode("ascii")


class Classifier:
    """Loads the trained models into memory once and classifies images with any of them."""

    def __init__(self, names=None, models_dir: Path = MODELS_DIR, results_dir: Path = RESULTS_DIR):
        self.class_names = json.loads((models_dir / "class_names.json").read_text())
        self.results = {path.stem: json.loads(path.read_text()) for path in sorted(Path(results_dir).glob("*.json"))}
        self.models = {}
        for name in names or [*MODEL_NAMES, QUANTIZED]:
            path = models_dir / ("quantized.onnx" if name == QUANTIZED else f"{name}.pth")
            if path.exists():
                self.models[name] = OnnxModel(path) if name == QUANTIZED else TorchModel(path, name, len(self.class_names))
        # One image at a time: timings are not disturbed by a second request, and the Grad-CAM hook
        # of one request never sees the image of another.
        self._lock = threading.Lock()

    def title(self, name: str) -> str:
        if name != QUANTIZED:
            return TITLES.get(name, name)
        # Notebook 06 quantizes the pretrained model with the best validation macro F1.
        pretrained = {n: r for n, r in self.results.items() if n in MODEL_NAMES}
        if not pretrained:
            return "Quantized model (int8 ONNX)"
        best = max(pretrained, key=lambda n: pretrained[n]["val_macro_f1"])
        return f"{TITLES[best]} int8 (ONNX)"

    def info(self) -> list[dict]:
        """What the web page shows about each loaded model. Test-set numbers come from the notebooks."""
        return [{"id": name, "title": self.title(name), "size_mb": round(model.size_mb, 1), "gradcam": model.gradcam,
                 "test_accuracy": self.results.get(name, {}).get("test_accuracy"),
                 "test_macro_f1": self.results.get(name, {}).get("test_macro_f1")}
                for name, model in self.models.items()]

    def warm_up(self):
        """The first call of a model is slow, so make it before the first real request."""
        image = np.full((256, 256, 3), 128, np.uint8)
        for name in self.models:
            self.predict(image, name, gradcam=self.models[name].gradcam)

    def probabilities(self, image_bgr: np.ndarray, model: str) -> np.ndarray:
        x = preprocess(image_bgr)
        with self._lock:
            logits = self.models[model](x)
        exp = np.exp(logits - logits.max())
        return exp / exp.sum()

    def predict(self, image_bgr: np.ndarray, model: str, top: int = 3, gradcam: bool = False) -> dict:
        entry = self.models[model]
        x = preprocess(image_bgr)
        with self._lock:
            start = time.perf_counter()
            logits = entry(x)
            milliseconds = (time.perf_counter() - start) * 1000
            exp = np.exp(logits - logits.max())
            p = exp / exp.sum()
            order = p.argsort()[::-1][:top]
            result = {
                "model": model,
                "title": self.title(model),
                "inference_time_ms": round(milliseconds, 1),
                "model_size_mb": round(entry.size_mb, 1),
                "top3": [{"label": self.class_names[i], "confidence": round(float(p[i]), 4),
                          "recycling_bin": RECYCLING_BIN.get(self.class_names[i], "Unknown")} for i in order],
                "gradcam_base64": None,
                "gradcam_ms": None,
            }
            if gradcam and entry.gradcam:
                start = time.perf_counter()
                cam = entry.heat_map(x, int(order[0]))  # explains the predicted class
                result["gradcam_base64"] = heat_map_png(cam, *image_bgr.shape[:2])
                result["gradcam_ms"] = round((time.perf_counter() - start) * 1000, 1)
        return result
