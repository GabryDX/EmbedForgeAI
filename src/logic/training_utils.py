import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CaptionedImageDataset(Dataset):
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
        return len(self.samples)

    def __getitem__(self, idx):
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
