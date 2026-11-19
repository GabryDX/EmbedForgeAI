import json
import tkinter as tk
from tkinter import filedialog, messagebox
from types import SimpleNamespace

from .defaults import DEFAULTS
from . import lr


def build_args(ui):
    return SimpleNamespace(
        dataset_dir=ui.dataset_folder_var.get().strip(),
        output_dir=ui.output_dir_var.get().strip(),
        model_family=ui.model_family_var.get().strip(),
        pretrained_model_name_or_path=ui.pretrained_model_var.get().strip(),
        placeholder_token=ui.placeholder_token_var.get().strip(),
        initializer_token=ui.initializer_token_var.get().strip() or None,

        learning_rate=ui.learning_rate_var.get(),
        train_batch_size=ui.train_batch_size_var.get(),
        max_train_steps=ui.max_train_steps_var.get(),
        num_train_epochs=ui.num_train_epochs_var.get(),
        early_stopping_patience=ui.early_stopping_patience_var.get(),
        early_stopping_min_delta=ui.early_stopping_min_delta_var.get(),
        seed=ui.seed_var.get(),
        num_workers=ui.num_workers_var.get(),

        weight_decay=ui.weight_decay_var.get(),
        adam_beta1=ui.adam_beta1_var.get(),
        adam_beta2=ui.adam_beta2_var.get(),
        adam_epsilon=ui.adam_epsilon_var.get(),

        gradient_accumulation_steps=ui.gradient_accumulation_steps_var.get(),
        max_grad_norm=ui.max_grad_norm_var.get(),

        resolution=ui.resolution_var.get(),
        center_crop=ui.center_crop_var.get(),
        disable_placeholder_injection=ui.disable_placeholder_injection_var.get(),
        caption_prefix=ui.caption_prefix_var.get().strip(),
        repeats=ui.repeats_var.get(),

        mixed_precision=ui.mixed_precision_var.get().strip(),

        lr_scheduler=ui.lr_scheduler_var.get().strip(),
        lr_warmup_steps=ui.lr_warmup_steps_var.get(),
        lr_num_cycles=ui.lr_num_cycles_var.get(),

        lr_start=lr.parse_optional_float(ui.lr_start_var.get()),
        lr_end=lr.parse_optional_float(ui.lr_end_var.get()),
        lr_warmup_start=lr.parse_optional_float(ui.lr_warmup_start_var.get()),

        lr_start_factor=lr.parse_required_float(ui.lr_start_factor_var.get()),
        lr_end_factor=lr.parse_required_float(ui.lr_end_factor_var.get()),
        lr_warmup_start_factor=lr.parse_required_float(ui.lr_warmup_start_factor_var.get()),
        lr_polynomial_power=ui.lr_polynomial_power_var.get(),

        logging_steps=ui.logging_steps_var.get(),
        save_steps=ui.save_steps_var.get(),
        save_best_on_improve=getattr(ui, "save_best_on_improve_var", None).get() if hasattr(ui, "save_best_on_improve_var") else True,
        preview_steps=ui.preview_steps_var.get(),

        preview_prompt=ui.preview_prompt_var.get().strip() or None,
        preview_inference_steps=ui.preview_inference_steps_var.get(),
        preview_guidance_scale=ui.preview_guidance_scale_var.get(),

        validation_samples_to_check=ui.validation_samples_to_check_var.get(),

        enable_attention_slicing=ui.enable_attention_slicing_var.get(),
        enable_vae_slicing=ui.enable_vae_slicing_var.get(),
        enable_vae_tiling=ui.enable_vae_tiling_var.get(),
        enable_xformers=ui.enable_xformers_var.get(),
        cache_latents=getattr(ui, "cache_latents_var", None).get() if hasattr(ui, "cache_latents_var") else True,
    )


def apply_settings_dict(ui, settings: dict):
    field_map = {
        "dataset_dir": ui.dataset_folder_var,
        "output_dir": ui.output_dir_var,
        "model_family": ui.model_family_var,
        "pretrained_model_name_or_path": ui.pretrained_model_var,
        "placeholder_token": ui.placeholder_token_var,
        "initializer_token": ui.initializer_token_var,

        "learning_rate": ui.learning_rate_var,
        "train_batch_size": ui.train_batch_size_var,
        "max_train_steps": ui.max_train_steps_var,
        "num_train_epochs": ui.num_train_epochs_var,
        "early_stopping_patience": ui.early_stopping_patience_var,
        "early_stopping_min_delta": ui.early_stopping_min_delta_var,
        "seed": ui.seed_var,
        "num_workers": ui.num_workers_var,

        "weight_decay": ui.weight_decay_var,
        "adam_beta1": ui.adam_beta1_var,
        "adam_beta2": ui.adam_beta2_var,
        "adam_epsilon": ui.adam_epsilon_var,

        "gradient_accumulation_steps": ui.gradient_accumulation_steps_var,
        "max_grad_norm": ui.max_grad_norm_var,

        "resolution": ui.resolution_var,
        "center_crop": ui.center_crop_var,
        "disable_placeholder_injection": ui.disable_placeholder_injection_var,
        "caption_prefix": ui.caption_prefix_var,
        "repeats": ui.repeats_var,

        "mixed_precision": ui.mixed_precision_var,

        "lr_scheduler": ui.lr_scheduler_var,
        "lr_warmup_steps": ui.lr_warmup_steps_var,
        "lr_num_cycles": ui.lr_num_cycles_var,

        "lr_start": ui.lr_start_var,
        "lr_end": ui.lr_end_var,
        "lr_warmup_start": ui.lr_warmup_start_var,

        "lr_start_factor": ui.lr_start_factor_var,
        "lr_end_factor": ui.lr_end_factor_var,
        "lr_warmup_start_factor": ui.lr_warmup_start_factor_var,
        "lr_polynomial_power": ui.lr_polynomial_power_var,

        "logging_steps": ui.logging_steps_var,
        "save_steps": ui.save_steps_var,
        "save_best_on_improve": getattr(ui, "save_best_on_improve_var", None),
        "preview_steps": ui.preview_steps_var,
        "cache_latents": getattr(ui, "cache_latents_var", None),

        "preview_prompt": ui.preview_prompt_var,
        "preview_inference_steps": ui.preview_inference_steps_var,
        "preview_guidance_scale": ui.preview_guidance_scale_var,

        "validation_samples_to_check": ui.validation_samples_to_check_var,

        "enable_attention_slicing": ui.enable_attention_slicing_var,
        "enable_vae_slicing": ui.enable_vae_slicing_var,
        "enable_vae_tiling": ui.enable_vae_tiling_var,
        "enable_xformers": ui.enable_xformers_var,
    }

    ui._lr_sync_guard = True
    try:
        for key, var in field_map.items():
            if var is None or key not in settings:
                continue

            value = settings[key]

            if isinstance(var, tk.StringVar):
                var.set("" if value is None else str(value))
            elif isinstance(var, tk.BooleanVar):
                var.set(bool(value))
            elif isinstance(var, tk.IntVar):
                if value is None or value == "":
                    continue
                var.set(int(value))
            elif isinstance(var, tk.DoubleVar):
                if value is None or value == "":
                    continue
                var.set(float(value))
            else:
                var.set(value)
    finally:
        ui._lr_sync_guard = False

    lr.with_lr_sync_guard(ui, lambda: lr.sync_all_abs_from_base_and_factors(ui))
    lr.schedule_lr_preview_update(ui)
    if hasattr(ui, "on_model_family_changed"):
        ui.on_model_family_changed()


def load_settings_from_json(ui):
    file_path = filedialog.askopenfilename(
        title="Load Settings JSON",
        filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
    )
    if not file_path:
        return

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            settings_data = json.load(f)
    except Exception as e:
        messagebox.showerror("Load Error", f"Could not load JSON file.\n\nError: {e}")
        return

    if not isinstance(settings_data, dict):
        messagebox.showerror("Invalid JSON", "The JSON root must be an object/dictionary.")
        return

    try:
        apply_settings_dict(ui, settings_data)
        messagebox.showinfo("Settings Loaded", f"Settings loaded successfully from:\n{file_path}")
    except Exception as e:
        messagebox.showerror("Apply Error", f"Could not apply settings.\n\nError: {e}")


def reset_all(ui):
    ui.dataset_folder_var.set(DEFAULTS["dataset_folder"])
    ui.output_dir_var.set(DEFAULTS["output_dir"])
    ui.model_family_var.set(DEFAULTS["model_family"])
    ui.pretrained_model_var.set(DEFAULTS["pretrained_model"])
    ui.placeholder_token_var.set(DEFAULTS["placeholder_token"])
    ui.initializer_token_var.set(DEFAULTS["initializer_token"])

    ui.learning_rate_var.set(DEFAULTS["learning_rate"])
    ui.train_batch_size_var.set(DEFAULTS["train_batch_size"])
    ui.max_train_steps_var.set(DEFAULTS["max_train_steps"])
    ui.num_train_epochs_var.set(DEFAULTS["num_train_epochs"])
    ui.early_stopping_patience_var.set(DEFAULTS["early_stopping_patience"])
    ui.early_stopping_min_delta_var.set(DEFAULTS["early_stopping_min_delta"])
    ui.seed_var.set(DEFAULTS["seed"])
    ui.num_workers_var.set(DEFAULTS["num_workers"])

    ui.weight_decay_var.set(DEFAULTS["weight_decay"])
    ui.adam_beta1_var.set(DEFAULTS["adam_beta1"])
    ui.adam_beta2_var.set(DEFAULTS["adam_beta2"])
    ui.adam_epsilon_var.set(DEFAULTS["adam_epsilon"])

    ui.gradient_accumulation_steps_var.set(DEFAULTS["gradient_accumulation_steps"])
    ui.max_grad_norm_var.set(DEFAULTS["max_grad_norm"])

    ui.resolution_var.set(DEFAULTS["resolution"])
    ui.center_crop_var.set(DEFAULTS["center_crop"])
    ui.disable_placeholder_injection_var.set(DEFAULTS["disable_placeholder_injection"])
    ui.caption_prefix_var.set(DEFAULTS["caption_prefix"])
    ui.repeats_var.set(DEFAULTS["repeats"])

    ui.mixed_precision_var.set(DEFAULTS["mixed_precision"])

    ui.lr_scheduler_var.set(DEFAULTS["lr_scheduler"])
    ui.lr_warmup_steps_var.set(DEFAULTS["lr_warmup_steps"])
    ui.lr_num_cycles_var.set(DEFAULTS["lr_num_cycles"])

    ui._lr_sync_guard = True
    try:
        ui.lr_start_var.set(DEFAULTS["lr_start"])
        ui.lr_end_var.set(DEFAULTS["lr_end"])
        ui.lr_warmup_start_var.set(DEFAULTS["lr_warmup_start"])

        ui.lr_start_factor_var.set(DEFAULTS["lr_start_factor"])
        ui.lr_end_factor_var.set(DEFAULTS["lr_end_factor"])
        ui.lr_warmup_start_factor_var.set(DEFAULTS["lr_warmup_start_factor"])
    finally:
        ui._lr_sync_guard = False

    ui.lr_polynomial_power_var.set(DEFAULTS["lr_polynomial_power"])

    ui.logging_steps_var.set(DEFAULTS["logging_steps"])
    ui.save_steps_var.set(DEFAULTS["save_steps"])
    ui.preview_steps_var.set(DEFAULTS["preview_steps"])

    ui.preview_prompt_var.set(DEFAULTS["preview_prompt"])
    ui.preview_inference_steps_var.set(DEFAULTS["preview_inference_steps"])
    ui.preview_guidance_scale_var.set(DEFAULTS["preview_guidance_scale"])

    ui.validation_samples_to_check_var.set(DEFAULTS["validation_samples_to_check"])

    ui.enable_attention_slicing_var.set(DEFAULTS["enable_attention_slicing"])
    ui.enable_vae_slicing_var.set(DEFAULTS["enable_vae_slicing"])
    ui.enable_vae_tiling_var.set(DEFAULTS["enable_vae_tiling"])
    ui.enable_xformers_var.set(DEFAULTS["enable_xformers"])
    if hasattr(ui, "save_best_on_improve_var"):
        ui.save_best_on_improve_var.set(DEFAULTS.get("save_best_on_improve", True))
    if hasattr(ui, "cache_latents_var"):
        ui.cache_latents_var.set(DEFAULTS.get("cache_latents", True))

    lr.with_lr_sync_guard(ui, lambda: lr.sync_all_abs_from_base_and_factors(ui))
    lr.update_lr_scheduler_visibility(ui)
    lr.schedule_lr_preview_update(ui)

    if hasattr(ui, "on_model_family_changed"):
        ui.on_model_family_changed()
