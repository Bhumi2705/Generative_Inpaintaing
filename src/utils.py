from PIL import Image
import os, time
import io

def save_output(image, out_dir="output/results"):
    os.makedirs(out_dir, exist_ok=True)
    filename = f"result_{int(time.time())}.png"
    filepath = os.path.join(out_dir, filename)
    image.save(filepath)
    return filepath

def load_image(uploaded_file):
    """
    uploaded_file: streamlit UploadedFile or file path or bytes-like
    Returns: PIL.Image RGB
    """
    if hasattr(uploaded_file, "read"):
        return Image.open(uploaded_file).convert("RGB")
    elif isinstance(uploaded_file, (bytes, bytearray)):
        return Image.open(io.BytesIO(uploaded_file)).convert("RGB")
    else:
        return Image.open(uploaded_file).convert("RGB")
