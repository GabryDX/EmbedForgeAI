import math
import os
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def resolve_lr_values(
    base_lr,
    lr_start=None,
    lr_end=None,
    lr_warmup_start=None,
    lr_start_factor=None,
    lr_end_factor=None,
    lr_warmup_start_factor=None,
):
    """
    Resolve learning rate configuration from either absolute values or factors.

    Precedence:
        absolute value > factor > default

    Defaults:
        start = base_lr
        end = start
        warmup_start = 0.0
    """
    if base_lr <= 0:
        raise ValueError("base_lr must be > 0")

    start = lr_start if lr_start is not None else base_lr * (
        1.0 if lr_start_factor is None else lr_start_factor
    )

    end = lr_end if lr_end is not None else base_lr * (
        1.0 if lr_end_factor is None else lr_end_factor
    )

    warmup_start = lr_warmup_start if lr_warmup_start is not None else base_lr * (
        0.0 if lr_warmup_start_factor is None else lr_warmup_start_factor
    )

    return {
        "base_lr": base_lr,
        "start": start,
        "end": end,
        "warmup_start": warmup_start,
        "start_factor": start / base_lr,
        "end_factor": end / base_lr,
        "warmup_start_factor": warmup_start / base_lr,
    }


def get_lr_lambda(
    scheduler_name,
    num_warmup_steps,
    num_training_steps,
    num_cycles=1,
    start_factor=1.0,
    end_factor=1.0,
    warmup_start_factor=0.0,
    polynomial_power=1.0,
):
    """
    Returns a learning rate lambda function for use with PyTorch LambdaLR.

    The lambda returns a multiplicative factor applied to the optimizer's base LR.

    Args:
        scheduler_name (str): One of:
            "constant", "constant_with_warmup", "linear", "cosine",
            "cosine_with_restarts", "polynomial".
        num_warmup_steps (int): Number of warmup steps.
        num_training_steps (int): Total number of training steps.
        num_cycles (int, optional): Number of cosine cycles for restarts.
        start_factor (float, optional): LR multiplier at start of main schedule.
        end_factor (float, optional): LR multiplier at end of main schedule.
        warmup_start_factor (float, optional): LR multiplier at step 0 during warmup.
        polynomial_power (float, optional): Power used by polynomial decay/interpolation.

    Returns:
        function: lambda(current_step) -> lr multiplier
    """
    if num_training_steps <= 0:
        raise ValueError("num_training_steps must be > 0")

    def interpolate(start, end, progress, mode="linear"):
        progress = min(max(progress, 0.0), 1.0)

        if mode == "linear":
            return start + (end - start) * progress

        if mode == "cosine":
            # smooth interpolation from start to end
            t = 0.5 * (1.0 - math.cos(math.pi * progress))
            return start + (end - start) * t

        if mode == "polynomial":
            t = progress ** polynomial_power
            return start + (end - start) * t

        raise ValueError(f"Unknown interpolation mode: {mode}")

    def lr_lambda(current_step: int):
        # Warmup phase: interpolate from warmup_start_factor -> start_factor
        if num_warmup_steps > 0 and current_step < num_warmup_steps:
            warmup_progress = float(current_step) / float(max(1, num_warmup_steps))
            return interpolate(
                warmup_start_factor,
                start_factor,
                warmup_progress,
                mode="linear",
            )

        # Constant scheduler
        if scheduler_name == "constant":
            return start_factor

        # Constant with warmup
        if scheduler_name == "constant_with_warmup":
            return start_factor

        # Main schedule progress after warmup
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        progress = min(max(progress, 0.0), 1.0)

        if scheduler_name == "linear":
            return interpolate(start_factor, end_factor, progress, mode="linear")

        if scheduler_name == "cosine":
            return interpolate(start_factor, end_factor, progress, mode="cosine")

        if scheduler_name == "cosine_with_restarts":
            if progress >= 1.0:
                return end_factor

            cycle_progress = (progress * num_cycles) % 1.0
            return interpolate(start_factor, end_factor, cycle_progress, mode="cosine")

        if scheduler_name == "polynomial":
            return interpolate(start_factor, end_factor, progress, mode="polynomial")

        raise ValueError(f"Unknown lr_scheduler: {scheduler_name}")

    return lr_lambda


def set_seed(seed):
    """
    Sets the random seed for reproducibility across numpy, random, and torch (including CUDA if available).

    Args:
        seed (int): The seed value to use.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CaptionedImageDataset(Dataset):
    """
    PyTorch Dataset for loading images and their captions from a folder.
    Each image can have an associated .txt file with its caption.
    Captions are processed to ensure the presence of a placeholder token.

    Supports:
    - SD1.x style single-tokenizer output
    - SDXL dual-tokenizer output

    If tokenizer_2 is provided and return_dual_token_ids=True, __getitem__ returns:
        {
            "pixel_values": ...,
            "input_ids_1": ...,
            "input_ids_2": ...,
            "caption": ...,
            "image_path": ...
        }

    Otherwise it returns:
        {
            "pixel_values": ...,
            "input_ids": ...,
            "caption": ...,
            "image_path": ...
        }

    Args:
        folder (str): Path to the folder containing images and captions.
        tokenizer: Tokenizer to use for processing captions.
        placeholder_token (str): Token to ensure in each caption.
        size (int, optional): Target size for image resizing. Default is 512.
        center_crop (bool, optional): Whether to center crop images before resizing. Default is False.
        ensure_placeholder (bool, optional): Whether to ensure placeholder_token is in the caption. Default is True.
        caption_prefix (str, optional): Prefix to add to captions. Default is "a photo of".
        tokenizer_2 (optional): Second tokenizer for dual-tokenizer support. Default is None.
        return_dual_token_ids (bool, optional): Whether to return input IDs for both tokenizers. Default is False.
    """
    def __init__(
        self,
        folder,
        tokenizer,
        placeholder_token,
        size=512,
        center_crop=False,
        ensure_placeholder=True,
        caption_prefix="a photo of",
        tokenizer_2=None,
        return_dual_token_ids=False,
        cache_in_memory=True,
    ):
        self.samples = []
        self.tokenizer = tokenizer
        self.tokenizer_2 = tokenizer_2
        self.return_dual_token_ids = bool(return_dual_token_ids and tokenizer_2 is not None)
        self.cache_in_memory = cache_in_memory
        self._cache = {}

        self.placeholder_token = placeholder_token
        self.size = size
        self.center_crop = center_crop
        self.ensure_placeholder = ensure_placeholder
        self.caption_prefix = caption_prefix

        if not os.path.isdir(folder):
            raise ValueError(f"Dataset folder does not exist: {folder}")

        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")):
                img_path = os.path.join(folder, fname)
                txt_path = os.path.splitext(img_path)[0] + ".txt"

                if os.path.exists(txt_path):
                    with open(txt_path, "r", encoding="utf-8") as f:
                        caption = f.read().strip()
                else:
                    caption = ""

                caption = self._prepare_caption(caption)
                self.samples.append((img_path, caption))

        if not self.samples:
            raise ValueError(f"No image samples found in folder: {folder}")

    def _prepare_caption(self, caption):
        """
        Prepares the image caption by ensuring the placeholder token is present,
        and applies prefix if needed.

        Args:
            caption (str): The original caption.

        Returns:
            str: The processed caption.
        """
        caption = (caption or "").strip()

        if self.ensure_placeholder:
            if self.placeholder_token not in caption:
                if caption:
                    caption = f"{self.caption_prefix} {self.placeholder_token}, {caption}"
                else:
                    caption = f"{self.caption_prefix} {self.placeholder_token}"
        elif not caption:
            caption = f"{self.caption_prefix} {self.placeholder_token}"

        return caption

    def _load_image(self, img_path):
        """
        Loads and preprocesses an image from the given path.

        Args:
            img_path (str): Path to the image.

        Returns:
            torch.Tensor: The preprocessed image tensor (C, H, W) in [-1, 1] range.
        """
        with Image.open(img_path) as im:
            image = im.convert("RGB")

        if self.center_crop:
            width, height = image.size
            crop = min(width, height)
            left = (width - crop) // 2
            top = (height - crop) // 2
            image = image.crop((left, top, left + crop, top + crop))

        resample_filter = getattr(getattr(Image, "Resampling", Image), "BICUBIC", Image.BICUBIC)
        image = image.resize((self.size, self.size), resample=resample_filter)

        image = np.array(image).astype(np.float32) / 255.0
        image = image * 2.0 - 1.0  # [0,1] -> [-1,1]
        image = torch.from_numpy(image).permute(2, 0, 1)  # C,H,W

        return image

    def _tokenize(self, tokenizer, caption):
        return tokenizer(
            caption,
            truncation=True,
            padding="max_length",
            max_length=tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids[0]

    def __len__(self):
        """
        Returns the number of samples in the dataset.

        Returns:
            int: Number of samples.
        """
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Retrieves the sample at the specified index, using in-memory cache when enabled.
        """
        if self.cache_in_memory and idx in self._cache:
            return self._cache[idx]

        img_path, caption = self.samples[idx]
        image = self._load_image(img_path)

        if self.return_dual_token_ids:
            input_ids_1 = self._tokenize(self.tokenizer, caption)
            input_ids_2 = self._tokenize(self.tokenizer_2, caption)

            item = {
                "pixel_values": image,
                "input_ids_1": input_ids_1,
                "input_ids_2": input_ids_2,
                "caption": caption,
                "image_path": img_path,
            }
        else:
            input_ids = self._tokenize(self.tokenizer, caption)
            item = {
                "pixel_values": image,
                "input_ids": input_ids,
                "caption": caption,
                "image_path": img_path,
            }

        if self.cache_in_memory:
            self._cache[idx] = item

        return item


class RepeatedDataset(Dataset):
    """
    Wraps a PyTorch dataset to repeat it multiple times.

    Args:
        base_dataset (Dataset): The dataset to repeat.
        repeats (int, optional): Number of times to repeat the dataset. Default is 1.
    """
    def __init__(self, base_dataset, repeats=1):
        self.base_dataset = base_dataset
        self.repeats = max(1, int(repeats))

    def __len__(self):
        """
        Returns the total number of samples in the repeated dataset.

        Returns:
            int: Total number of samples.
        """
        return len(self.base_dataset) * self.repeats

    def __getitem__(self, idx):
        """
        Retrieves the sample at the specified index, repeating as needed.

        Args:
            idx (int): Index of the sample.

        Returns:
            Any: The sample from the base dataset.
        """
        return self.base_dataset[idx % len(self.base_dataset)]
