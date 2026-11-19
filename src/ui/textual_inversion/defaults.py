DEFAULTS = {
    "dataset_folder": "",
    "output_dir": "output_embedding",
    "model_family": "sd15",
    "pretrained_model": "runwayml/stable-diffusion-v1-5",
    "placeholder_token": "",
    "initializer_token": "",

    "learning_rate": 5e-4,
    "train_batch_size": 4,
    "max_train_steps": 1000,
    "num_train_epochs": 0,
    "early_stopping_patience": 0,
    "early_stopping_min_delta": 0.0,
    "seed": 42,
    "num_workers": 2,

    "weight_decay": 1e-2,
    "adam_beta1": 0.9,
    "adam_beta2": 0.999,
    "adam_epsilon": 1e-8,

    "gradient_accumulation_steps": 1,
    "max_grad_norm": 1.0,

    "resolution": 512,
    "center_crop": False,
    "disable_placeholder_injection": False,
    "caption_prefix": "a photo of",
    "repeats": 100,

    "mixed_precision": "fp16",

    "lr_scheduler": "constant_with_warmup",
    "lr_warmup_steps": 100,
    "lr_num_cycles": 1,

    "lr_start": "0.0005",
    "lr_end": "0.0005",
    "lr_warmup_start": "0.0",

    "lr_start_factor": "1.0",
    "lr_end_factor": "1.0",
    "lr_warmup_start_factor": "0.0",
    "lr_polynomial_power": 1.0,

    "logging_steps": 10,
    "save_steps": 200,
    "save_best_on_improve": True,
    "preview_steps": 100,

    "preview_prompt": "",
    "preview_inference_steps": 20,
    "preview_guidance_scale": 7.5,

    "validation_samples_to_check": 32,

    "enable_attention_slicing": True,
    "enable_vae_slicing": False,
    "enable_vae_tiling": False,
    "enable_xformers": False,
    "cache_latents": True,
}
