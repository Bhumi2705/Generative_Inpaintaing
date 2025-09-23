import torch
from diffusers import StableDiffusionInpaintPipeline, DDIMScheduler
from PIL import Image

_pipe_cache = {}

def load_model():
    """
    Load Stable Diffusion v2 inpainting pipeline with DDIM scheduler.
    """
    global _pipe_cache
    if "pipe" in _pipe_cache:
        return _pipe_cache["pipe"]

    model_id = "stabilityai/stable-diffusion-2-inpainting"

    # use float16 on GPU
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    # ✅ Use DDIMScheduler instead of default PNDM
    scheduler = DDIMScheduler.from_pretrained(model_id, subfolder="scheduler")

    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        model_id,
        scheduler=scheduler,
        torch_dtype=dtype,
        safety_checker=None,  # optional
        revision="fp16" if torch.cuda.is_available() else None
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = pipe.to(device)

    _pipe_cache["pipe"] = pipe
    return pipe

def run_inpainting(pipe, image, mask, prompt, negative_prompt="", style="realistic",
                   num_inference_steps=25, guidance_scale=7.5):
    """
    Run inpainting with prompt, negative prompt, and style
    """
    style_map = {
        "realistic": "high quality, photorealistic",
        "cartoon": "cartoon style, flat colors, bold outlines",
        "anime": "anime style, vibrant colors, sharp lines",
        "sketch": "pencil sketch, monochrome, line art"
    }
    style_suffix = style_map.get(style, "")
    final_prompt = f"{prompt}, {style_suffix}".strip(", ")

    result = pipe(
        prompt=final_prompt,
        negative_prompt=negative_prompt or None,
        image=image,
        mask_image=mask,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale
    ).images[0]

    return result
