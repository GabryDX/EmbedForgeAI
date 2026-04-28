"""
Module for generating automatic captions for images in a folder using BLIP and BLIP-2 models.
Supports both concise and descriptive captioning styles.
"""
import os
import argparse
from PIL import Image
import torch
from transformers import (
    BlipProcessor, BlipForConditionalGeneration,
    Blip2Processor, Blip2ForConditionalGeneration
)


def generate_captions(image_folder: str, mode: str, model_name: str) -> None:
    """
    Generate captions for all images in a folder using the specified model and mode.

    Args:
        image_folder (str): Path to the folder containing images.
        mode (str): Captioning style, either 'concise' or 'descriptive'.
        model_name (str): Model to use for captioning. Supported values:
            'blip-base', 'blip-large', 'blip2-opt-1.3b', 'blip2-flan-t5-xl', 'blip2-opt-2.7b'.

    Raises:
        ValueError: If an unsupported model_name is provided.
    """
    image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.gif', '.webp'}
    model_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models", "step4")

    model_map = {
        "blip-base": (BlipProcessor, BlipForConditionalGeneration, "Salesforce/blip-image-captioning-base", False),
        "blip-large": (BlipProcessor, BlipForConditionalGeneration, "Salesforce/blip-image-captioning-large", False),
        "blip2-opt-1.3b": (Blip2Processor, Blip2ForConditionalGeneration, "Salesforce/blip2-opt-1.3b", True),
        "blip2-flan-t5-xl": (Blip2Processor, Blip2ForConditionalGeneration, "Salesforce/blip2-flan-t5-xl", True),
        "blip2-opt-2.7b": (Blip2Processor, Blip2ForConditionalGeneration, "Salesforce/blip2-opt-2.7b", True),
    }

    if model_name not in model_map:
        raise ValueError(
            "Unsupported model. Choose from 'blip-base', 'blip-large', 'blip2-opt-1.3b', 'blip2-flan-t5-xl', or 'blip2-opt-2.7b'.")

    ProcessorCls, ModelCls, pretrained_name, use_blip2 = model_map[model_name]
    processor = ProcessorCls.from_pretrained(pretrained_name, cache_dir=model_dir)
    model = ModelCls.from_pretrained(pretrained_name, cache_dir=model_dir)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    # Set parameters based on mode
    if mode == "descriptive":
        prompt = "Describe this image in detail:"
        gen_kwargs = dict(max_length=60, num_beams=5, no_repeat_ngram_size=3)
    else:  # 'concise'
        prompt = None
        gen_kwargs = dict(max_length=30, num_beams=1, no_repeat_ngram_size=1)

    for filename in os.listdir(image_folder):
        name, ext = os.path.splitext(filename)
        if ext.lower() not in image_extensions:
            continue
        image_path = os.path.join(image_folder, filename)
        txt_path = os.path.join(image_folder, f"{name}.txt")
        try:
            with Image.open(image_path) as img:
                raw_image = img.convert('RGB')
        except Exception as e:
            print(f"Skipping {filename}: {e}")
            continue

        with torch.no_grad():
            if prompt:
                inputs = processor(raw_image, prompt, return_tensors="pt").to(device)
            else:
                inputs = processor(raw_image, return_tensors="pt").to(device)
            out = model.generate(**inputs, **gen_kwargs)
            description = processor.decode(out[0], skip_special_tokens=True).strip()

        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(description)
        print(f"Captioned {filename}: {description}")

    print("Automatic captions generated for each image.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate automatic captions for images in a folder.")
    """
    Command-line interface for generating image captions.
    Parses arguments and calls generate_captions().
    """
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
            "blip2-opt-1.3b",
            "blip2-flan-t5-xl",
            "blip2-opt-2.7b",
        ],
        default="blip-base",
        help="Model to use: 'blip-base' (default, fast) or 'blip2-opt-2.7b' (large, high quality)"
    )
    args = parser.parse_args()
    generate_captions(args.image_folder, args.mode, args.model)
