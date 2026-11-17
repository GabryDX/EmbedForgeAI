"""
Generate automatic captions for images in a folder using BLIP / BLIP-2.

Optimizations:
- Centralized model registry
- torch.inference_mode() for lower overhead
- Safer and simpler device handling
- Optional skipping of existing .txt captions
- Pathlib for cleaner path operations
- Reduced branching in generation loop
- Better CUDA memory cleanup
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Callable

from PIL import Image, UnidentifiedImageError
import torch
from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    Blip2Processor,
    Blip2ForConditionalGeneration,
)

try:
    from transformers import BitsAndBytesConfig
    BNB_AVAILABLE = True
except ImportError:
    BitsAndBytesConfig = None
    BNB_AVAILABLE = False


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}


@dataclass(frozen=True)
class ModelSpec:
    processor_cls: type
    model_cls: type
    pretrained: str
    is_blip2: bool


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "blip-base": ModelSpec(
        processor_cls=BlipProcessor,
        model_cls=BlipForConditionalGeneration,
        pretrained="Salesforce/blip-image-captioning-base",
        is_blip2=False,
    ),
    "blip-large": ModelSpec(
        processor_cls=BlipProcessor,
        model_cls=BlipForConditionalGeneration,
        pretrained="Salesforce/blip-image-captioning-large",
        is_blip2=False,
    ),
    "blip2-flan-t5-xl": ModelSpec(
        processor_cls=Blip2Processor,
        model_cls=Blip2ForConditionalGeneration,
        pretrained="Salesforce/blip2-flan-t5-xl",
        is_blip2=True,
    ),
    "blip2-opt-2.7b": ModelSpec(
        processor_cls=Blip2Processor,
        model_cls=Blip2ForConditionalGeneration,
        pretrained="Salesforce/blip2-opt-2.7b",
        is_blip2=True,
    ),
    "blip2-opt-6.7b": ModelSpec(
        processor_cls=Blip2Processor,
        model_cls=Blip2ForConditionalGeneration,
        pretrained="Salesforce/blip2-opt-6.7b",
        is_blip2=True,
    ),
}


def get_device() -> torch.device:
    """
    Returns the torch.device object, preferring CUDA if available.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clear_memory() -> None:
    """
    Frees up CUDA memory by clearing cache and collecting IPC garbage, if running on CUDA.
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def get_model_dir() -> Path:
    """
    Returns the path to the model directory for step 4.
    """
    return Path(__file__).resolve().parents[2] / "models" / "step4"


def prepare_image(image_path: Path, max_image_size: Optional[int] = 1024) -> Image.Image:
    """
    Loads and processes an image from disk, converting it to RGB and resizing to max_image_size.

    Args:
        image_path (Path): Path to the image file.
        max_image_size (Optional[int]): The largest size for any dimension after resizing.
    Returns:
        Image.Image: Processed PIL Image object.
    """
    with Image.open(image_path) as img:
        w, h = img.size
        if w > 16384 or h > 16384:
            raise ValueError(f"Image dimensions ({w}x{h}) exceed maximum allowed safety limit.")
        image = img.convert("RGB")
        if max_image_size and max_image_size > 0:
            image.thumbnail((max_image_size, max_image_size), Image.Resampling.LANCZOS)
        return image


def get_generation_config(mode: str, is_blip2: bool) -> tuple[Optional[str], dict]:
    """
    Returns prompt and generation configuration dictionary for the selected caption mode.

    Args:
        mode (str): Either "concise" or "descriptive".
        is_blip2 (bool): True if BLIP-2 model, False if BLIP-1.
    Returns:
        tuple[Optional[str], dict]: Prompt and model.generate options.
    """
    if mode == "descriptive":
        prompt = "Describe this image in detail."
        if is_blip2:
            return prompt, {
                "max_new_tokens": 40,
                "num_beams": 2,
                "do_sample": False,
                "repetition_penalty": 1.1,
            }
        return prompt, {
            "max_length": 60,
            "num_beams": 5,
            "no_repeat_ngram_size": 3,
        }

    if is_blip2:
        return None, {
            "max_new_tokens": 20,
            "num_beams": 1,
            "do_sample": False,
        }
    return None, {
        "max_length": 30,
        "num_beams": 1,
        "no_repeat_ngram_size": 1,
    }


def replace_caption_word(
    caption: str,
    replace_word: Optional[str] = None,
    replace_token: Optional[str] = None,
    case_sensitive: bool = False,
) -> str:
    """
    Replace a whole word in the caption with a custom token.

    Example:
        "a man in a white shirt" -> "a <John> in a white shirt"
    """
    if not replace_word or not replace_token:
        return caption

    flags = 0 if case_sensitive else re.IGNORECASE
    pattern = rf"\b{re.escape(replace_word)}\b"
    return re.sub(pattern, replace_token, caption, flags=flags)


def load_model_and_processor(model_name: str, model_dir: Path):
    """
    Loads the HuggingFace processor and model based on MODEL_REGISTRY and specified model name.
    Handles device and memory configuration.

    Args:
        model_name (str): Name of the model (must be in MODEL_REGISTRY).
        model_dir (Path): Path to directory for caching and storage.
    Returns:
        Tuple: (processor, model, is_blip2)
    """
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unsupported model: {model_name}")

    spec = MODEL_REGISTRY[model_name]
    device = get_device()

    processor = spec.processor_cls.from_pretrained(
        spec.pretrained,
        cache_dir=str(model_dir),
    )

    model_kwargs = {
        "cache_dir": str(model_dir),
        "low_cpu_mem_usage": True,
    }

    if spec.is_blip2:
        if device.type == "cuda":
            if BNB_AVAILABLE:
                model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
                model_kwargs["device_map"] = "auto"
            else:
                model_kwargs["torch_dtype"] = torch.float16
                model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["device_map"] = "cpu"
    else:
        if device.type == "cuda":
            model_kwargs["torch_dtype"] = torch.float16

    model = spec.model_cls.from_pretrained(spec.pretrained, **model_kwargs)

    # Only move non-BLIP2 models manually.
    if not spec.is_blip2:
        model = model.to(device)

    model.eval()
    return processor, model, spec.is_blip2


def move_inputs_to_model_device(inputs: dict, model, is_blip2: bool) -> dict:
    """
    Ensures all tensor inputs are moved to the correct device for the model.
    Especially important when device_map="auto" is used with BLIP-2.

    Args:
        inputs (dict): Model input tensors.
        model: Model object whose device must be matched.
        is_blip2 (bool): True for BLIP-2 models (device_map="auto" may be used).
    Returns:
        dict: Inputs with all tensors moved to correct device.
    """
    if not is_blip2:
        device = next(model.parameters()).device
        return {k: v.to(device) for k, v in inputs.items()}

    # BLIP-2 may be loaded with device_map="auto"
    first_param = next(model.parameters(), None)
    if first_param is None or first_param.device.type == "meta":
        return inputs

    return {k: v.to(first_param.device) for k, v in inputs.items()}


def iter_image_files(folder: Path):
    """
    Yields all image files in a folder (filtered by extension and sorted).
    Args:
        folder (Path): Directory path.
    Yields:
        Path: Image file path.
    """
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def generate_captions(
    image_folder: str,
    mode: str,
    model_name: str,
    max_image_size: int = 1024,
    skip_existing: bool = True,
    replace_word: Optional[str] = None,
    replace_token: Optional[str] = None,
    replace_word_case_sensitive: bool = False,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> None:
    """
    Main function to generate captions for all images in a folder using selected model and options.
    Will optionally skip files with existing .txt captions.

    Args:
        image_folder (str): Path to image directory.
        mode (str): Captioning mode ('concise' or 'descriptive').
        model_name (str): Key for model registry (see MODEL_REGISTRY).
        max_image_size (int): Largest dimension for each image.
        skip_existing (bool): If True, skip images with existing .txt files.
        replace_word (Optional[str]): Word to replace in caption.
        replace_token (Optional[str]): Token to insert.
        replace_word_case_sensitive (bool): Case sensitive replacement.
        on_progress (Optional[Callable]): Callback receiving (current_idx, total_count, message).
        should_stop (Optional[Callable]): Callback returning True if cancellation requested.
    """
    folder = Path(image_folder)
    if not folder.is_dir():
        raise ValueError(f"Not a valid folder: {folder}")

    image_files = list(iter_image_files(folder))
    total_images = len(image_files)

    if total_images == 0:
        print(f"No images found in {folder}")
        return

    model_dir = get_model_dir()
    processor, model, is_blip2 = load_model_and_processor(model_name, model_dir)
    prompt, gen_kwargs = get_generation_config(mode, is_blip2)

    for idx, image_path in enumerate(image_files, start=1):
        if should_stop and should_stop():
            print("Caption generation stopped by user.")
            break

        txt_path = image_path.with_suffix(".txt")

        if skip_existing and txt_path.exists():
            print(f"Skipping {image_path.name}: caption already exists")
            if on_progress:
                on_progress(idx, total_images, f"Skipped (exists): {image_path.name}")
            continue


        try:
            # Load and preprocess image
            image = prepare_image(image_path, max_image_size=max_image_size)
        except (UnidentifiedImageError, OSError, ValueError) as e:
            print(f"Skipping {image_path.name}: {e}")
            continue

        try:
            # Prepare inputs for processor/model
            processor_kwargs = {"images": image, "return_tensors": "pt"}
            if prompt is not None:
                processor_kwargs["text"] = prompt

            with torch.inference_mode():
                inputs = processor(**processor_kwargs)
                inputs = move_inputs_to_model_device(inputs, model, is_blip2)

                output = model.generate(**inputs, **gen_kwargs)
                caption = processor.decode(output[0], skip_special_tokens=True).strip()

            caption = replace_caption_word(
                caption=caption,
                replace_word=replace_word,
                replace_token=replace_token,
                case_sensitive=replace_word_case_sensitive,
            )

            # Write caption
            txt_path.write_text(caption, encoding="utf-8")
            print(f"Captioned {image_path.name}: {caption}")
            if on_progress:
                on_progress(idx, total_images, f"Captioned {image_path.name}")


        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(
                    f"OOM while processing {image_path.name}. "
                    f"Try smaller --max-image-size or a smaller model."
                )
                clear_memory()
                continue
            raise
        finally:
            clear_memory()

    print("Automatic captions generated for each image.")


def parse_args():
    """
    Parses command line arguments for image folder, mode, model, and other options.
    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Generate automatic captions for images in a folder."
    )
    parser.add_argument("image_folder", type=str, help="Path to the image folder")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["concise", "descriptive"],
        default="concise",
        help="Captioning style",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=list(MODEL_REGISTRY.keys()),
        default="blip-base",
        help="Model to use",
    )
    parser.add_argument(
        "--max-image-size",
        type=int,
        default=1024,
        help="Resize images so the longest side is at most this value",
    )
    parser.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Regenerate captions even if .txt files already exist",
    )
    parser.add_argument(
        "--replace-word",
        type=str,
        default=None,
        help="Whole word to replace in generated captions (e.g. 'man')",
    )
    parser.add_argument(
        "--replace-token",
        type=str,
        default=None,
        help="Replacement token to insert (e.g. '<John>')",
    )
    parser.add_argument(
        "--replace-word-case-sensitive",
        action="store_true",
        help="Make caption word replacement case-sensitive",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_captions(
        image_folder=args.image_folder,
        mode=args.mode,
        model_name=args.model,
        max_image_size=args.max_image_size,
        skip_existing=not args.no_skip_existing,
        replace_word=args.replace_word,
        replace_token=args.replace_token,
        replace_word_case_sensitive=args.replace_word_case_sensitive,
    )
