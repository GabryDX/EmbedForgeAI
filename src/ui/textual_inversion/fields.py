from .presets import PRESET_NAMES


def get_sections(ui):
    paths_fields = [
        {
            "label": "Training Preset:",
            "var": ui.preset_profile_var,
            "width": 32,
            "browse": None,
            "help": "Load optimized settings for common training goals",
            "type": "combo",
            "values": PRESET_NAMES,
        },
        {
            "label": "Model Family:",
            "var": ui.model_family_var,
            "width": 18,
            "browse": None,
            "help": "Choose SD1.5 or SDXL trainer",
            "type": "combo",
            "values": ["sd15", "sdxl"],
        },
        {
            "label": "Dataset Folder:",
            "var": ui.dataset_folder_var,
            "width": 40,
            "browse": ui.select_dataset_folder,
            "help": "Folder with images and optional .txt captions",
        },
        {
            "label": "Output Dir:",
            "var": ui.output_dir_var,
            "width": 40,
            "browse": ui.select_output_dir,
            "help": "Where to save outputs",
        },
        {
            "label": "Pretrained Model:",
            "var": ui.pretrained_model_var,
            "width": 40,
            "browse": None,
            "help": "HuggingFace StableDiffusion model id or local path",
        },
        {
            "label": "Placeholder Token:",
            "var": ui.placeholder_token_var,
            "width": 30,
            "browse": None,
            "help": "Token to train, e.g. <my_token>",
        },
        {
            "label": "Initializer Token:",
            "var": ui.initializer_token_var,
            "width": 30,
            "browse": None,
            "help": "Existing token to initialize from, e.g. dog",
        },
    ]

    training_fields = [
        {"label": "Learning Rate:", "var": ui.learning_rate_var, "width": 12, "help": "Optimizer base learning rate"},
        {
            "label": "Train Batch Size:",
            "var": ui.train_batch_size_var,
            "width": 12,
            "help": "Batch size for training",
            "type": "combo",
            "values": [1, 2, 4, 8, 16],
        },
        {"label": "Max Train Steps:", "var": ui.max_train_steps_var, "width": 12, "help": "If > 0, overrides epochs"},
        {"label": "Num Train Epochs:", "var": ui.num_train_epochs_var, "width": 12, "help": "Used if max_train_steps <= 0"},
        {"label": "Repeats:", "var": ui.repeats_var, "width": 12, "help": "Virtual dataset repetition count"},
        {"label": "Seed:", "var": ui.seed_var, "width": 12, "help": "Random seed for reproducibility"},
        {"label": "Num Workers:", "var": ui.num_workers_var, "width": 12, "help": "Dataloader workers"},
    ]

    optimizer_fields = [
        {"label": "Weight Decay:", "var": ui.weight_decay_var, "width": 12, "help": "AdamW weight decay"},
        {"label": "Adam Beta1:", "var": ui.adam_beta1_var, "width": 12, "help": "AdamW beta1"},
        {"label": "Adam Beta2:", "var": ui.adam_beta2_var, "width": 12, "help": "AdamW beta2"},
        {"label": "Adam Epsilon:", "var": ui.adam_epsilon_var, "width": 12, "help": "AdamW epsilon"},
        {
            "label": "Grad Accumulation:",
            "var": ui.gradient_accumulation_steps_var,
            "width": 12,
            "help": "Gradient accumulation steps",
            "type": "combo",
            "values": [1, 2, 4, 8, 16],
        },
        {"label": "Max Grad Norm:", "var": ui.max_grad_norm_var, "width": 12, "help": "Gradient clipping"},
    ]

    dataset_fields = [
        {
            "label": "Resolution:",
            "var": ui.resolution_var,
            "width": 12,
            "help": "Training image resolution",
            "type": "combo",
            "values": [256, 384, 512, 640, 768, 1024],
        },
        {"label": "Caption Prefix:", "var": ui.caption_prefix_var, "width": 40, "help": "Default prompt prefix"},
        {
            "label": "Validation Samples:",
            "var": ui.validation_samples_to_check_var,
            "width": 12,
            "help": "Dataset token validation sample count",
        },
    ]

    precision_fields = [
        {
            "label": "Mixed Precision:",
            "var": ui.mixed_precision_var,
            "width": 12,
            "help": "Precision mode",
            "type": "combo",
            "values": ["no", "fp16", "bf16"],
        },
    ]

    logging_fields = [
        {"label": "Logging Steps:", "var": ui.logging_steps_var, "width": 12, "help": "How often to log"},
        {"label": "Save Steps:", "var": ui.save_steps_var, "width": 12, "help": "How often to save embeddings"},
        {"label": "Preview Steps:", "var": ui.preview_steps_var, "width": 12, "help": "How often to generate preview"},
        {"label": "Preview Prompt:", "var": ui.preview_prompt_var, "width": 40, "help": "Optional custom preview prompt"},
        {
            "label": "Preview Inference Steps:",
            "var": ui.preview_inference_steps_var,
            "width": 12,
            "help": "Preview generation steps",
            "type": "combo",
            "values": [10, 20, 30, 50],
        },
        {"label": "Preview Guidance Scale:", "var": ui.preview_guidance_scale_var, "width": 12, "help": "Preview CFG scale"},
    ]

    early_stop_fields = [
        {"label": "Early Stop Patience:", "var": ui.early_stopping_patience_var, "width": 12, "help": "0 disables early stopping"},
        {"label": "Early Stop Min Delta:", "var": ui.early_stopping_min_delta_var, "width": 12, "help": "Minimum loss improvement required"},
    ]

    return [
        ("Paths / Model", paths_fields),
        ("Training Core", training_fields),
        ("Optimizer", optimizer_fields),
        ("Image / Dataset Processing", dataset_fields),
        ("Precision", precision_fields),
        ("Logging / Saving / Preview", logging_fields),
        ("Early Stopping", early_stop_fields),
    ]
