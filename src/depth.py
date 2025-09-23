import torch
from PIL import Image
import numpy as np

# Try importing transformers (for real depth)
try:
    from transformers import DPTFeatureExtractor, DPTForDepthEstimation
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False

_model_cache = {}

def load_depth_model(device=None):
    """
    Load Intel MiDaS (DPT Hybrid) model if available.
    If fails (no internet / blocked), fallback to None.
    """
    global _model_cache

    if not HF_AVAILABLE:
        return None, None, "cpu"

    if "depth" in _model_cache:
        return _model_cache["depth"]

    try:
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model_name = "Intel/dpt-hybrid-midas"

        extractor = DPTFeatureExtractor.from_pretrained(model_name)
        model = DPTForDepthEstimation.from_pretrained(model_name).to(device)

        _model_cache["depth"] = (extractor, model, device)
        return extractor, model, device

    except Exception as e:
        print("⚠️ Could not load HuggingFace depth model, using fallback:", e)
        return None, None, "cpu"

def generate_depth_map(pil_img: Image.Image) -> Image.Image:
    """
    Generate depth map using DPT model if available,
    else fallback to simple grayscale for demo.
    """
    extractor, model, device = load_depth_model()

    if extractor and model:
        try:
            img = pil_img.convert("RGB")
            inputs = extractor(images=img, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model(**inputs)
                depth = outputs.predicted_depth

            depth = depth.squeeze().cpu().numpy()
            depth_min, depth_max = depth.min(), depth.max()
            depth = (255 * (depth - depth_min) / (depth_max - depth_min)).astype("uint8")

            depth_img = Image.fromarray(depth)
            return depth_img
        except Exception as e:
            print("⚠️ Depth estimation failed, fallback to grayscale:", e)

    # 🔄 Fallback: simple grayscale (fake depth)
    return pil_img.convert("L")
