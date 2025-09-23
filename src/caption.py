import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image

_model_cache = {}

def load_caption_model(device=None):
    """
    Loads BLIP captioning model (base).
    Caches model & processor to speed subsequent calls.
    """
    global _model_cache
    if "blip" in _model_cache:
        return _model_cache["blip"]

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model_name = "Salesforce/blip-image-captioning-base"  # small and good for captions

    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name).to(device)
    _model_cache["blip"] = (processor, model, device)
    return processor, model, device

def generate_caption(pil_image, max_length=40, num_beams=3):
    """
    Returns a text caption for the given PIL.Image
    """
    processor, model, device = load_caption_model()
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    inputs = processor(images=pil_image, return_tensors="pt").to(device)
    out = model.generate(**inputs, max_length=max_length, num_beams=num_beams)
    caption = processor.decode(out[0], skip_special_tokens=True)
    return caption
