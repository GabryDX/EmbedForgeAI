from __future__ import annotations

from typing import Any, Dict

TRAINING_PRESETS: Dict[str, Dict[str, Any]] = {
    "👤 Face / Portrait (SD 1.5)": {
        "model_family": "sd15",
        "pretrained_model": "runwayml/stable-diffusion-v1-5",
        "resolution": 512,
        "learning_rate": 5e-4,
        "train_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "max_train_steps": 2000,
        "lr_scheduler": "cosine_with_restarts",
        "lr_warmup_steps": 100,
        "repeats": 100,
        "caption_prefix": "a photo of",
        "mixed_precision": "fp16",
        "enable_attention_slicing": True,
        "enable_vae_slicing": False,
        "enable_vae_tiling": False,
        "enable_xformers": False,
    },
    "🎨 Art Style / Aesthetic (SD 1.5)": {
        "model_family": "sd15",
        "pretrained_model": "runwayml/stable-diffusion-v1-5",
        "resolution": 512,
        "learning_rate": 1e-3,
        "train_batch_size": 2,
        "gradient_accumulation_steps": 1,
        "max_train_steps": 3000,
        "lr_scheduler": "linear",
        "lr_warmup_steps": 200,
        "repeats": 100,
        "caption_prefix": "in the style of",
        "mixed_precision": "fp16",
        "enable_attention_slicing": True,
        "enable_vae_slicing": False,
        "enable_vae_tiling": False,
        "enable_xformers": False,
    },
    "🚀 Character / Concept (SDXL 1024px)": {
        "model_family": "sdxl",
        "pretrained_model": "stabilityai/stable-diffusion-xl-base-1.0",
        "resolution": 1024,
        "learning_rate": 1e-4,
        "train_batch_size": 1,
        "gradient_accumulation_steps": 2,
        "max_train_steps": 1500,
        "lr_scheduler": "constant_with_warmup",
        "lr_warmup_steps": 100,
        "repeats": 50,
        "caption_prefix": "a photo of",
        "mixed_precision": "fp16",
        "enable_attention_slicing": True,
        "enable_vae_slicing": True,
        "enable_vae_tiling": False,
        "enable_xformers": False,
    },
    "⚡ Low VRAM Budget (6-8 GB GPU)": {
        "model_family": "sd15",
        "pretrained_model": "runwayml/stable-diffusion-v1-5",
        "resolution": 512,
        "learning_rate": 5e-4,
        "train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "max_train_steps": 2000,
        "lr_scheduler": "cosine_with_restarts",
        "lr_warmup_steps": 100,
        "repeats": 100,
        "caption_prefix": "a photo of",
        "mixed_precision": "fp16",
        "enable_attention_slicing": True,
        "enable_vae_slicing": True,
        "enable_vae_tiling": True,
        "enable_xformers": True,
    },
    "🎯 Pascal / GTX 1080 Ti (SD 1.5)": {
        "model_family": "sd15",
        "pretrained_model": "runwayml/stable-diffusion-v1-5",
        "resolution": 512,
        "learning_rate": 5e-4,
        "train_batch_size": 1,
        "gradient_accumulation_steps": 2,
        "max_train_steps": 2000,
        "lr_scheduler": "cosine_with_restarts",
        "lr_warmup_steps": 100,
        "repeats": 100,
        "caption_prefix": "a photo of",
        "mixed_precision": "fp16",
        "enable_attention_slicing": True,
        "enable_vae_slicing": True,
        "enable_vae_tiling": False,
        "enable_xformers": False,
    },
}

PRESET_NAMES = ["(Custom / Manual)"] + list(TRAINING_PRESETS.keys())


def apply_training_preset(ui: Any, preset_name: str) -> bool:
    """
    Apply a named preset to the training UI or config target.
    Returns True if a preset was applied, False if custom/unknown.
    """
    if preset_name not in TRAINING_PRESETS:
        return False

    preset = TRAINING_PRESETS[preset_name]
    for key, val in preset.items():
        var_name = f"{key}_var"
        var = getattr(ui, var_name, None)
        if var is not None:
            var.set(val)

    if hasattr(ui, "on_model_family_changed"):
        ui.on_model_family_changed()

    return True
