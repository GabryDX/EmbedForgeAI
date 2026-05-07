import math
import os
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def get_lr_lambda(scheduler_name, num_warmup_steps, num_training_steps, num_cycles=1):
    """
    Returns a learning rate lambda function for use with PyTorch learning rate schedulers.

    Args:
        scheduler_name (str): The name of the scheduler. One of:
            "constant", "constant_with_warmup", "linear", "cosine", "cosine_with_restarts", "polynomial".
        num_warmup_steps (int): Number of warmup steps.
        num_training_steps (int): Total number of training steps.
        num_cycles (int, optional): Number of cycles for cosine annealing with restarts. Default is 1.

    Returns:
        function: A function that computes the LR multiplier for the current step.

    Raises:
        ValueError: If an unknown scheduler name is provided.
    """
    def lr_lambda(current_step: int):
        # Handle warmup phase: linearly increase LR from 0 to 1 over warmup steps
        if num_warmup_steps > 0 and current_step < num_warmup_steps:
            # During warmup, LR increases linearly from 0 to 1
            return float(current_step) / float(max(1, num_warmup_steps))

        # Constant scheduler: LR stays at base LR for all steps after warmup
        if scheduler_name == "constant":
            return 1.0

        # Constant with warmup scheduler: LR stays at base LR after warmup
        if scheduler_name == "constant_with_warmup":
            return 1.0

        # Calculate progress after warmup (as a value between 0 and 1)
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        # Clamp progress to [0, 1]
        progress = min(max(progress, 0.0), 1.0)

        # Linear scheduler: LR decreases linearly from 1 to 0 over training steps
        if scheduler_name == "linear":
            return max(0.0, 1.0 - progress)

        # Cosine scheduler: LR follows half a cosine wave from 1 to 0
        if scheduler_name == "cosine":
            # math.cos(pi * progress) goes from 1 to -1 as progress goes from 0 to 1
            # 0.5 * (1 + cos(...)) goes from 1 to 0
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        # Cosine with restarts scheduler: LR follows multiple cosine cycles
        if scheduler_name == "cosine_with_restarts":
            # If progress is done, return 0
            if progress >= 1.0:
                return 0.0
            # Modulo progress by the number of cycles to restart cosine
            return 0.5 * (1.0 + math.cos(math.pi * ((progress * num_cycles) % 1.0)))

        # Polynomial scheduler: LR decreases polynomially (power of 1 here, so linear)
        if scheduler_name == "polynomial":
            # (1 - progress) to the power of 1, can be changed for different decay rates
            return max(0.0, (1.0 - progress) ** 1.0)

        # Raise error if scheduler name is not recognized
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

    Args:
        folder (str): Path to the folder containing images and captions.
        tokenizer: Tokenizer to use for processing captions.
        placeholder_token (str): Token to ensure in each caption.
        size (int, optional): Target size for image resizing. Default is 512.
        center_crop (bool, optional): Whether to center crop images before resizing. Default is False.
        ensure_placeholder (bool, optional): Whether to ensure placeholder_token is in the caption. Default is True.
        caption_prefix (str, optional): Prefix to add to captions. Default is "a photo of".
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
    ):
        self.samples = []
        self.tokenizer = tokenizer
        self.placeholder_token = placeholder_token
        self.size = size
        self.center_crop = center_crop
        self.ensure_placeholder = ensure_placeholder
        self.caption_prefix = caption_prefix

        for fname in os.listdir(folder):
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
        image = Image.open(img_path).convert("RGB")

        if self.center_crop:
            width, height = image.size
            crop = min(width, height)
            left = (width - crop) // 2
            top = (height - crop) // 2
            image = image.crop((left, top, left + crop, top + crop))

        image = image.resize((self.size, self.size), resample=Image.BICUBIC)

        image = np.array(image).astype(np.float32) / 255.0
        image = image * 2.0 - 1.0  # [0,1] -> [-1,1]
        image = torch.from_numpy(image).permute(2, 0, 1)  # C,H,W

        return image

    def __len__(self):
        """
        Returns the number of samples in the dataset.

        Returns:
            int: Number of samples.
        """
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Retrieves the sample at the specified index.

        Args:
            idx (int): Index of the sample.

        Returns:
            dict: A dictionary containing:
                - "pixel_values": The image tensor.
                - "input_ids": Tokenized caption tensor.
                - "caption": The processed caption string.
                - "image_path": Path to the image.
        """
        img_path, caption = self.samples[idx]
        image = self._load_image(img_path)

        input_ids = self.tokenizer(
            caption,
            truncation=True,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids[0]

        return {
            "pixel_values": image,
            "input_ids": input_ids,
            "caption": caption,
            "image_path": img_path,
        }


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
