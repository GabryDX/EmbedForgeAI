"""
Module for generating automatic captions for images in a folder using BLIP and BLIP-2 models.
Supports both concise and descriptive captioning styles.

Optimized for lower-VRAM GPUs (e.g. GTX 1080 Ti 11GB) by:
- loading BLIP-2 in 8-bit when possible
- automatically using CPU offload / device_map="auto"
- using float16 on CUDA for BLIP/BLIP-2 where supported
- reducing generation settings for large models
- processing one image at a time with cache cleanup
- optional image resizing before inference

Added:
- optional face-only captioning mode via --face-only
- detects the most prominent face and crops the image to that region
- falls back to full image if no face is detected
"""

import os
import argparse
from typing import Optional

from PIL import Image
import torch
from transformers import (
    BlipProcessor, BlipForConditionalGeneration,
    Blip2Processor, Blip2ForConditionalGeneration
)

try:
    # Optional: enables 8-bit loading for large BLIP-2 models
    from transformers import BitsAndBytesConfig
    BNB_AVAILABLE = True
except ImportError:
    BitsAndBytesConfig = None
    BNB_AVAILABLE = False

try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    cv2 = None
    np = None
    CV2_AVAILABLE = False


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def clear_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def load_model_and_processor(model_name: str, model_dir: str):
    """
    Load processor and model with memory-optimized settings.
    """

    model_map = {
        "blip-base": {
            "processor": BlipProcessor,
            "model": BlipForConditionalGeneration,
            "pretrained": "Salesforce/blip-image-captioning-base",
            "is_blip2": False,
        },
        "blip-large": {
            "processor": BlipProcessor,
            "model": BlipForConditionalGeneration,
            "pretrained": "Salesforce/blip-image-captioning-large",
            "is_blip2": False,
        },
        "blip2-flan-t5-xl": {
            "processor": Blip2Processor,
            "model": Blip2ForConditionalGeneration,
            "pretrained": "Salesforce/blip2-flan-t5-xl",
            "is_blip2": True,
        },
        "blip2-opt-2.7b": {
            "processor": Blip2Processor,
            "model": Blip2ForConditionalGeneration,
            "pretrained": "Salesforce/blip2-opt-2.7b",
            "is_blip2": True,
        },
        "blip2-opt-6.7b": {
            "processor": Blip2Processor,
            "model": Blip2ForConditionalGeneration,
            "pretrained": "Salesforce/blip2-opt-6.7b",
            "is_blip2": True,
        },
    }

    if model_name not in model_map:
        raise ValueError(
            "Unsupported model. Choose from "
            "'blip-base', 'blip-large', 'blip2-flan-t5-xl', "
            "'blip2-opt-2.7b', 'blip2-opt-6.7b'."
        )

    cfg = model_map[model_name]
    ProcessorCls = cfg["processor"]
    ModelCls = cfg["model"]
    pretrained_name = cfg["pretrained"]
    is_blip2 = cfg["is_blip2"]

    processor = ProcessorCls.from_pretrained(pretrained_name, cache_dir=model_dir)

    device = get_device()

    # BLIP-2 models are much larger, so use aggressive memory optimization.
    if is_blip2:
        model_kwargs = {
            "cache_dir": model_dir,
            "low_cpu_mem_usage": True,
        }

        if device == "cuda":
            # 1080 Ti does NOT support bfloat16, but float16 is fine.
            # 8-bit quantization helps a lot for BLIP-2.
            if BNB_AVAILABLE:
                quant_config = BitsAndBytesConfig(
                    load_in_8bit=True
                )
                model_kwargs["quantization_config"] = quant_config
                model_kwargs["device_map"] = "auto"
            else:
                # Fallback if bitsandbytes is unavailable
                model_kwargs["torch_dtype"] = torch.float16
                model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["device_map"] = "cpu"

        model = ModelCls.from_pretrained(pretrained_name, **model_kwargs)

    else:
        # Smaller BLIP models
        if device == "cuda":
            model = ModelCls.from_pretrained(
                pretrained_name,
                cache_dir=model_dir,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
            ).to(device)
        else:
            model = ModelCls.from_pretrained(
                pretrained_name,
                cache_dir=model_dir,
                low_cpu_mem_usage=True,
            ).to(device)

    model.eval()
    return processor, model, is_blip2


def detect_largest_face(image: Image.Image, face_expand: float = 0.35) -> Optional[Image.Image]:
    """
    Detect the largest face in the image and return a cropped PIL image.
    Falls back to None if no face is detected or OpenCV is unavailable.

    face_expand expands the detected face bounding box to include some context.
    """
    if not CV2_AVAILABLE:
        return None

    image_rgb = image.convert("RGB")
    image_np = np.array(image_rgb)
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    if len(faces) == 0:
        return None

    # Choose the largest detected face
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

    expand_w = int(w * face_expand)
    expand_h = int(h * face_expand)

    x1 = max(0, x - expand_w)
    y1 = max(0, y - expand_h)
    x2 = min(image.width, x + w + expand_w)
    y2 = min(image.height, y + h + expand_h)

    return image.crop((x1, y1, x2, y2))


def prepare_image(
    image_path: str,
    max_image_size: Optional[int] = 1024,
    face_only: bool = False,
    face_expand: float = 0.35
) -> Image.Image:
    """
    Open image, optionally crop to face region, and optionally downscale
    to reduce VRAM usage.
    """
    with Image.open(image_path) as img:
        image = img.convert("RGB")

        if face_only:
            face_crop = detect_largest_face(image, face_expand=face_expand)
            if face_crop is not None:
                image = face_crop

        if max_image_size is not None:
            image.thumbnail((max_image_size, max_image_size), Image.Resampling.LANCZOS)

        return image


def generate_captions(
    image_folder: str,
    mode: str,
    model_name: str,
    max_image_size: int = 1024,
    face_only: bool = False,
    face_expand: float = 0.35
) -> None:
    """
    Generate captions for all images in a folder using the specified model and mode.

    Args:
        image_folder: Path to the folder containing images.
        mode: 'concise' or 'descriptive'.
        model_name: Model to use.
        max_image_size: Downscale large images before inference to reduce memory use.
        face_only: If True, crop to the largest detected face before captioning.
        face_expand: Expand detected face crop to include some surrounding context.
    """
    image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.gif', '.webp'}
    model_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        "models",
        "step4"
    )

    processor, model, is_blip2 = load_model_and_processor(model_name, model_dir)
    device = get_device()

    # More conservative generation parameters for large BLIP-2 models
    if mode == "descriptive":
        if face_only:
            prompt = "Describe this face in detail."
        else:
            prompt = "Describe this image in detail."

        if is_blip2:
            gen_kwargs = dict(
                max_new_tokens=40,
                num_beams=2,
                do_sample=False,
                repetition_penalty=1.1
            )
        else:
            gen_kwargs = dict(
                max_length=60,
                num_beams=5,
                no_repeat_ngram_size=3
            )
    else:
        prompt = "Describe the face." if face_only and is_blip2 else None

        if is_blip2:
            gen_kwargs = dict(
                max_new_tokens=20,
                num_beams=1,
                do_sample=False
            )
        else:
            gen_kwargs = dict(
                max_length=30,
                num_beams=1,
                no_repeat_ngram_size=1
            )

    files = sorted(os.listdir(image_folder))

    for filename in files:
        name, ext = os.path.splitext(filename)
        if ext.lower() not in image_extensions:
            continue

        image_path = os.path.join(image_folder, filename)
        txt_path = os.path.join(image_folder, f"{name}.txt")

        try:
            raw_image = prepare_image(
                image_path,
                max_image_size=max_image_size,
                face_only=face_only,
                face_expand=face_expand
            )
        except Exception as e:
            print(f"Skipping {filename}: {e}")
            continue

        try:
            with torch.no_grad():
                if prompt:
                    inputs = processor(images=raw_image, text=prompt, return_tensors="pt")
                else:
                    inputs = processor(images=raw_image, return_tensors="pt")

                # For quantized BLIP-2 with device_map="auto", don't force everything to one device.
                if not is_blip2 or device == "cpu":
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                else:
                    # For BLIP-2 loaded with accelerate/device_map
                    first_param = next(model.parameters(), None)
                    if first_param is not None and first_param.device.type != "meta":
                        model_device = first_param.device
                        inputs = {k: v.to(model_device) for k, v in inputs.items()}

                output = model.generate(**inputs, **gen_kwargs)
                description = processor.decode(output[0], skip_special_tokens=True).strip()

            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(description)

            print(f"Captioned {filename}: {description}")

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"OOM while processing {filename}. Try smaller --max-image-size or shorter generation.")
                clear_memory()
                continue
            raise
        finally:
            clear_memory()

    print("Automatic captions generated for each image.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate automatic captions for images in a folder."
    )

    parser.add_argument("image_folder", type=str, help="Path to the image folder")

    parser.add_argument(
        "--mode",
        type=str,
        choices=["concise", "descriptive"],
        default="concise",
        help="Captioning style: 'concise' for short captions (default), 'descriptive' for detailed captions"
    )

    parser.add_argument(
        "--model",
        type=str,
        choices=[
            "blip-base",
            "blip-large",
            "blip2-flan-t5-xl",
            "blip2-opt-2.7b",
            "blip2-opt-6.7b",
        ],
        default="blip-base",
        help="Model to use: 'blip-base' (default, fast) or 'blip2-opt-2.7b' (large, high quality)"
    )

    parser.add_argument(
        "--max-image-size",
        type=int,
        default=1024,
        help="Resize images so the longest side is at most this value to reduce VRAM usage"
    )

    parser.add_argument(
        "--face-only",
        action="store_true",
        help="If set, detect and crop the largest face before captioning"
    )

    parser.add_argument(
        "--face-expand",
        type=float,
        default=0.35,
        help="Expand detected face crop by this ratio to include some surrounding context"
    )

    args = parser.parse_args()
    generate_captions(
        args.image_folder,
        args.mode,
        args.model,
        max_image_size=args.max_image_size,
        face_only=args.face_only,
        face_expand=args.face_expand
    )
