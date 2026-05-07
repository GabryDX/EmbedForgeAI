# Modern, robust script for textual inversion training for SD 1.5

import os
import json
import math
import argparse
import logging
from datetime import datetime
from contextlib import nullcontext

import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from tqdm import tqdm
from diffusers import StableDiffusionPipeline, DDPMScheduler
from glob import glob

# Import shared training utilities
try:
    from .training_utils import (
        get_lr_lambda,
        resolve_lr_values,
        set_seed,
        CaptionedImageDataset,
        RepeatedDataset,
    )
except ImportError:
    from training_utils import (
        get_lr_lambda,
        resolve_lr_values,
        set_seed,
        CaptionedImageDataset,
        RepeatedDataset,
    )


class TextualInversionTrainer:
    def __init__(self, args):
        self.args = args
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

        set_seed(args.seed)
        os.makedirs(args.output_dir, exist_ok=True)

        self.embeddings_dir = os.path.join(args.output_dir, "embeddings")
        self.previews_dir = os.path.join(args.output_dir, "previews")

        os.makedirs(self.embeddings_dir, exist_ok=True)
        os.makedirs(self.previews_dir, exist_ok=True)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # precision setup
        if self.device.type == "cuda":
            if args.mixed_precision == "fp16":
                self.weight_dtype = torch.float16
                self.amp_dtype = torch.float16
                self.use_amp = True
                self.use_grad_scaler = True
            elif args.mixed_precision == "bf16":
                self.weight_dtype = torch.bfloat16
                self.amp_dtype = torch.bfloat16
                self.use_amp = True
                self.use_grad_scaler = False
            else:  # "no"
                self.weight_dtype = torch.float32
                self.amp_dtype = None
                self.use_amp = False
                self.use_grad_scaler = False
        else:
            self.weight_dtype = torch.float32
            self.amp_dtype = None
            self.use_amp = False
            self.use_grad_scaler = False

        logging.info("Loading Stable Diffusion pipeline...")

        self.pipe = StableDiffusionPipeline.from_pretrained(
            self._load_pretrained_model(),
            torch_dtype=self.weight_dtype,
            safety_checker=None,
            requires_safety_checker=False,
        ).to(self.device)  # Move the entire pipeline to the correct device

        # Memory optimizations
        self._enable_memory_optimizations()

        self.tokenizer = self.pipe.tokenizer
        self.text_encoder = self.pipe.text_encoder
        self.vae = self.pipe.vae
        self.unet = self.pipe.unet

        # Use a proper training noise scheduler
        self.noise_scheduler = DDPMScheduler.from_config(self.pipe.scheduler.config)

        # Freeze everything first
        self.vae.requires_grad_(False)
        self.unet.requires_grad_(False)
        self.text_encoder.requires_grad_(False)

        self.vae.eval()
        self.unet.eval()
        self.text_encoder.eval()  # Only update embedding

        # Add placeholder token if not present
        if args.placeholder_token not in self.tokenizer.get_vocab():
            num_added = self.tokenizer.add_tokens([args.placeholder_token])
            if num_added == 0:
                raise ValueError(f"Failed to add placeholder token: {args.placeholder_token}")
            self.text_encoder.resize_token_embeddings(len(self.tokenizer))
            logging.info(f"Added placeholder token {args.placeholder_token} to tokenizer.")

        # Only train the embedding for the placeholder token
        self.token_id = self.tokenizer.convert_tokens_to_ids(args.placeholder_token)
        if self.token_id == self.tokenizer.unk_token_id:
            raise ValueError(f"Placeholder token mapped to unk token: {args.placeholder_token}")

        # Train only embedding weights
        self.embedding_layer = self.text_encoder.get_input_embeddings()
        self.embedding_layer.weight.requires_grad_(True)

        # Optionally initialize placeholder from an existing token
        if args.initializer_token:
            init_ids = self.tokenizer.encode(args.initializer_token, add_special_tokens=False)
            if len(init_ids) != 1:
                raise ValueError("--initializer_token must map to exactly one token.")
            init_token_id = init_ids[0]
            with torch.no_grad():
                self.embedding_layer.weight[self.token_id] = (
                    self.embedding_layer.weight[init_token_id].detach().clone()
                )

        # Save original embeddings so we can restore non-placeholder rows
        # Snapshot original embeddings after resize/init
        self.original_embeddings = self.embedding_layer.weight.detach().clone()

        self.optimizer = torch.optim.AdamW(
            [self.embedding_layer.weight],
            lr=args.learning_rate,
            betas=(args.adam_beta1, args.adam_beta2),
            weight_decay=args.weight_decay,
            eps=args.adam_epsilon,
        )

        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_grad_scaler)

        # Prepare dataset and dataloader
        base_dataset = CaptionedImageDataset(
            args.dataset_dir,
            self.tokenizer,
            args.placeholder_token,
            size=args.resolution,
            center_crop=args.center_crop,
            ensure_placeholder=not args.disable_placeholder_injection,
            caption_prefix=args.caption_prefix,
        )

        if len(base_dataset) == 0:
            raise ValueError(f"No training samples found in dataset_dir={args.dataset_dir}")

        self.base_dataset = base_dataset
        self.dataset = RepeatedDataset(base_dataset, repeats=args.repeats)

        self._validate_dataset_token_usage()

        self.dataloader = DataLoader(
            self.dataset,
            batch_size=args.train_batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=args.num_workers,
            pin_memory=(self.device.type == "cuda"),
            persistent_workers=(args.num_workers > 0),
        )

        self.num_update_steps_per_epoch = max(
            1, math.ceil(len(self.dataloader) / args.gradient_accumulation_steps)
        )

        if args.max_train_steps is None or args.max_train_steps <= 0:
            if args.num_train_epochs is None or args.num_train_epochs <= 0:
                raise ValueError("You must provide either --max_train_steps > 0 or --num_train_epochs > 0")
            self.args.max_train_steps = args.num_train_epochs * self.num_update_steps_per_epoch
            logging.info(
                f"Derived max_train_steps={self.args.max_train_steps} from "
                f"num_train_epochs={args.num_train_epochs}"
            )
        elif args.num_train_epochs is not None and args.num_train_epochs > 0:
            logging.info(
                f"Both max_train_steps={args.max_train_steps} and num_train_epochs={args.num_train_epochs} set; "
                f"using max_train_steps."
            )

        self.lr_config = resolve_lr_values(
            base_lr=args.learning_rate,
            lr_start=args.lr_start,
            lr_end=args.lr_end,
            lr_warmup_start=args.lr_warmup_start,
            lr_start_factor=args.lr_start_factor,
            lr_end_factor=args.lr_end_factor,
            lr_warmup_start_factor=args.lr_warmup_start_factor,
        )

        logging.info(
            "LR schedule resolved: base_lr=%.8f, warmup_start=%.8f, start=%.8f, end=%.8f",
            self.lr_config["base_lr"],
            self.lr_config["warmup_start"],
            self.lr_config["start"],
            self.lr_config["end"],
        )

        lr_lambda = get_lr_lambda(
            scheduler_name=args.lr_scheduler,
            num_warmup_steps=args.lr_warmup_steps,
            num_training_steps=self.args.max_train_steps,
            num_cycles=args.lr_num_cycles,
            start_factor=self.lr_config["start_factor"],
            end_factor=self.lr_config["end_factor"],
            warmup_start_factor=self.lr_config["warmup_start_factor"],
            polynomial_power=args.lr_polynomial_power,
        )
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

        self._save_metadata()

    def _safe_token_name(self):
        token = self.args.placeholder_token or "token"
        token = token.strip().strip("<>")
        safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in token)
        return safe or "token"

    def _load_pretrained_model(self):
        # Custom logic: if model id, download to model/step5 and always load from there
        model_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
            "models",
            "step5",
        )
        os.makedirs(model_dir, exist_ok=True)
        model_path = model_dir
        pretrained = self.args.pretrained_model_name_or_path
        if os.path.isdir(pretrained):
            model_path = pretrained
        else:
            logging.info(os.path.join(model_path, "model_index.json"))
            if not any("model_index.json" in files for files in os.listdir(model_path)):
                logging.info(f"Downloading model {pretrained} to {model_path}...")
                _ = StableDiffusionPipeline.from_pretrained(
                    pretrained,
                    torch_dtype=self.weight_dtype,
                    cache_dir=model_path
                )
            candidates = glob(os.path.join(model_path, "**", "model_index.json"), recursive=True)
            if not candidates:
                raise FileNotFoundError(f"Could not find model_index.json under {model_path}")
            model_path = os.path.dirname(candidates[0])
        return model_path

    def _enable_memory_optimizations(self):
        if self.args.enable_attention_slicing:
            try:
                self.pipe.enable_attention_slicing()
                logging.info("Enabled attention slicing")
            except Exception as e:
                logging.warning(f"Could not enable attention slicing: {e}")

        if self.args.enable_vae_slicing:
            try:
                self.pipe.vae.enable_slicing()
                logging.info("Enabled VAE slicing")
            except Exception as e:
                logging.warning(f"Could not enable VAE slicing: {e}")

        if self.args.enable_vae_tiling:
            try:
                self.pipe.vae.enable_tiling()
                logging.info("Enabled VAE tiling")
            except Exception as e:
                logging.warning(f"Could not enable VAE tiling: {e}")

        if self.args.enable_xformers:
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
                logging.info("Enabled xformers memory efficient attention")
            except Exception as e:
                logging.warning(f"Could not enable xformers: {e}")

    def _validate_dataset_token_usage(self):
        """
        Validate that the placeholder token appears in tokenized training examples.
        This assumes CaptionedImageDataset returns tokenized input_ids.
        """
        found_count = 0
        checked = min(len(self.base_dataset), self.args.validation_samples_to_check)

        for i in range(checked):
            sample = self.base_dataset[i]
            input_ids = sample["input_ids"]
            if isinstance(input_ids, torch.Tensor):
                contains = (input_ids == self.token_id).any().item()
            else:
                contains = self.token_id in input_ids
            if contains:
                found_count += 1

        if found_count == 0:
            raise ValueError(
                f"Placeholder token {self.args.placeholder_token} was not found in any of the "
                f"first {checked} tokenized dataset samples. Training would not work."
            )

        logging.info(f"Placeholder token found in {found_count}/{checked} checked samples.")

        if found_count < checked:
            logging.warning(
                f"Placeholder token missing from some samples ({checked - found_count}/{checked}). "
                f"This may weaken training unless your dataset intentionally mixes prompts."
            )

    def _restore_non_placeholder_embeddings(self):
        with torch.no_grad():
            orig = self.original_embeddings.to(self.embedding_layer.weight.device)
            mask = torch.ones(
                self.embedding_layer.weight.shape[0],
                dtype=torch.bool,
                device=self.embedding_layer.weight.device,
            )
            mask[self.token_id] = False
            self.embedding_layer.weight[mask] = orig[mask]

    def _autocast_context(self):
        if self.use_amp:
            return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)
        return nullcontext()

    def _save_preview(self, global_step, call_cb):
        try:
            prompt = self.args.preview_prompt or f"a photo of {self.args.placeholder_token}"
            with torch.no_grad():
                with self._autocast_context():
                    image = self.pipe(
                        prompt,
                        num_inference_steps=self.args.preview_inference_steps,
                        guidance_scale=self.args.preview_guidance_scale,
                    ).images[0]
            image = image.resize((256, 256), Image.LANCZOS)

            # Save image to output dir
            os.makedirs(self.previews_dir, exist_ok=True)
            save_path = os.path.join(self.previews_dir, f"preview_step_{global_step}.png")
            image.save(save_path)

            call_cb("on_image", image, global_step)
            logging.info(f"Saved preview image to {save_path}")
        except Exception as e:
            call_cb("on_log", f"Image error: {e}", "error")
            logging.error(f"Image error: {e}")

    def _save_embedding(self, global_step=None):
        learned_embedding = self.embedding_layer.weight[self.token_id].detach().cpu()

        token_name = self._safe_token_name()

        if global_step is None:
            filename = f"learned_embeds_{token_name}.pt"
        else:
            filename = f"learned_embeds_{token_name}_step_{global_step}.pt"

        os.makedirs(self.embeddings_dir, exist_ok=True)
        save_path = os.path.join(self.embeddings_dir, filename)

        torch.save({self.args.placeholder_token: learned_embedding}, save_path)
        logging.info(f"Learned embedding saved to {save_path}")
        return save_path

    def _save_metadata(self):
        metadata = {
            **vars(self.args),
            "device": str(self.device),
            "torch_dtype": str(self.weight_dtype),
            "placeholder_token": self.args.placeholder_token,
            "placeholder_token_id": int(self.token_id),
            "base_dataset_size": len(self.base_dataset),
            "effective_dataset_size": len(self.dataset),
            "repeats": self.args.repeats,
            "num_update_steps_per_epoch": self.num_update_steps_per_epoch,
            "num_trainable_parameters": int(
                sum(p.numel() for p in [self.embedding_layer.weight] if p.requires_grad)
            ),
            "model_name_or_path": self.args.pretrained_model_name_or_path,
            "resolved_learning_rate": getattr(self, "lr_config", None),
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }

        save_path = os.path.join(self.args.output_dir, "training_metadata.json")
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        logging.info(f"Saved metadata to {save_path}")

    def save_final_artifacts(self):
        save_path = self._save_embedding(global_step=None)
        self.tokenizer.save_pretrained(self.args.output_dir)
        logging.info(f"Tokenizer saved to {self.args.output_dir}")
        return save_path

    def train(self, callbacks=None, should_stop=None):
        """
        Train the embedding. Optionally accepts:
        - callbacks: dict with keys 'on_status', 'on_progress', 'on_log', 'on_loss', 'on_image', 'on_complete', 'on_error'
        - should_stop: callable returning True if training should stop (for UI/runner integration)
        """
        import traceback

        callbacks = callbacks or {}
        should_stop = should_stop or (lambda: False)

        def call_cb(name, *args, **kwargs):
            cb = callbacks.get(name)
            if cb:
                try:
                    cb(*args, **kwargs)
                except Exception:
                    logging.warning(f"Callback {name} error:\n{traceback.format_exc()}")

        try:
            call_cb("on_status", "Start training...")
            call_cb("on_progress", 0, self.args.max_train_steps)

            mse_loss = torch.nn.MSELoss()
            global_step = 0
            accum_step = 0
            self.optimizer.zero_grad(set_to_none=True)

            best_loss = float("inf")
            early_stop_counter = 0

            progress_bar = tqdm(total=self.args.max_train_steps, desc="Training")

            while global_step < self.args.max_train_steps:
                for batch in self.dataloader:
                    if should_stop() or global_step >= self.args.max_train_steps:
                        break

                    input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                    pixel_values = batch["pixel_values"].to(
                        self.device,
                        dtype=self.pipe.vae.dtype,
                        non_blocking=True
                    )

                    # 1. Encode images to latents
                    with torch.no_grad():
                        latents = self.pipe.vae.encode(pixel_values).latent_dist.sample()
                        latents = latents * self.pipe.vae.config.scaling_factor

                    # 2. Sample random noise and timesteps
                    noise = torch.randn_like(latents)
                    bsz = latents.shape[0]
                    timesteps = torch.randint(
                        0,
                        self.noise_scheduler.config.num_train_timesteps,
                        (bsz,),
                        device=self.device
                    ).long()

                    # 3. Add noise to the latents
                    noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

                    with self._autocast_context():
                        # 4. Get text encoder hidden states
                        encoder_hidden_states = self.text_encoder(input_ids)[0]

                        # 5. Predict the noise residual with UNet
                        noise_pred = self.unet(
                            noisy_latents,
                            timesteps,
                            encoder_hidden_states,
                        ).sample

                        # 6. Compute MSE loss
                        if self.noise_scheduler.config.prediction_type == "epsilon":
                            target = noise
                        elif self.noise_scheduler.config.prediction_type == "v_prediction":
                            target = self.noise_scheduler.get_velocity(latents, noise, timesteps)
                        else:
                            raise ValueError(
                                f"Unknown prediction type: {self.noise_scheduler.config.prediction_type}"
                            )

                        loss = mse_loss(noise_pred.float(), target.float())
                        loss = loss / self.args.gradient_accumulation_steps

                    if self.use_grad_scaler:
                        self.scaler.scale(loss).backward()
                    else:
                        loss.backward()

                    accum_step += 1

                    if accum_step % self.args.gradient_accumulation_steps == 0:
                        if self.use_grad_scaler:
                            self.scaler.unscale_(self.optimizer)
                            if self.args.max_grad_norm > 0:
                                torch.nn.utils.clip_grad_norm_(
                                    [self.embedding_layer.weight],
                                    self.args.max_grad_norm,
                                )
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                        else:
                            if self.args.max_grad_norm > 0:
                                torch.nn.utils.clip_grad_norm_(
                                    [self.embedding_layer.weight],
                                    self.args.max_grad_norm,
                                )
                            self.optimizer.step()

                        self.lr_scheduler.step()
                        self.optimizer.zero_grad(set_to_none=True)

                        # Keep only placeholder token updated
                        self._restore_non_placeholder_embeddings()

                        global_step += 1
                        progress_bar.update(1)
                        call_cb("on_progress", global_step, self.args.max_train_steps)

                        actual_loss = loss.item() * self.args.gradient_accumulation_steps
                        current_lr = self.lr_scheduler.get_last_lr()[0]
                        call_cb("on_loss", global_step, actual_loss)

                        if self.args.early_stopping_patience > 0:
                            if actual_loss < (best_loss - self.args.early_stopping_min_delta):
                                best_loss = actual_loss
                                early_stop_counter = 0
                            else:
                                early_stop_counter += 1

                            if early_stop_counter >= self.args.early_stopping_patience:
                                stop_msg = (
                                    f"Early stopping triggered at step {global_step}. "
                                    f"Best loss={best_loss:.6f}, current loss={actual_loss:.6f}"
                                )
                                call_cb("on_log", stop_msg, "warning")
                                if "on_log" not in callbacks:
                                    logging.warning(stop_msg)
                                global_step = self.args.max_train_steps
                                break

                        if global_step % self.args.logging_steps == 0:
                            msg = f"Step {global_step}: loss={actual_loss:.6f}, lr={current_lr:.8f}"
                            call_cb("on_log", msg, "info")
                            if "on_log" not in callbacks:
                                logging.info(msg)

                        # Save intermediate embeddings
                        if self.args.save_steps > 0 and global_step % self.args.save_steps == 0:
                            self._save_embedding(global_step=global_step)

                        # Generate and show sample image, and save it
                        if self.args.preview_steps > 0 and global_step % self.args.preview_steps == 0:
                            self._save_preview(global_step, call_cb)

            progress_bar.close()

            # Save the learned embedding
            call_cb("on_status", "Saving embedding...")
            final_path = self.save_final_artifacts()

            call_cb("on_log", f"Final embedding saved to {final_path}", "info")
            call_cb("on_log", "Training complete.", "info")
            call_cb("on_status", "Training Complete.")
            # if callbacks.get("on_complete") and not should_stop():
            #     callbacks["on_complete"]()

        except Exception as e:
            call_cb("on_log", f"Error: {e}", "error")
            if "on_log" not in callbacks:
                logging.exception("Training failed")
            # if callbacks.get("on_error"):
            #     callbacks["on_error"](traceback.format_exc())
            raise


def main():
    parser = argparse.ArgumentParser(description="Train a textual inversion embedding for Stable Diffusion 1.5")

    parser.add_argument("--dataset_dir", type=str, required=True, help="Path to folder with 512x512 images and .txt captions")
    parser.add_argument("--output_dir", type=str, default="output_embedding", help="Where to save the learned embedding")
    parser.add_argument("--pretrained_model_name_or_path", type=str, default="runwayml/stable-diffusion-v1-5", help="Stable Diffusion 1.5 model")
    parser.add_argument("--placeholder_token", type=str, required=True, help="Token to train, e.g. <my_token>")
    parser.add_argument("--initializer_token", type=str, default=None, help="Optional token to initialize from")

    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)

    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--max_train_steps", type=int, default=1000, help="If <= 0, derived from num_train_epochs")
    parser.add_argument("--num_train_epochs", type=int, default=None, help="Used when max_train_steps is <= 0 or not set")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--early_stopping_patience", type=int, default=0)
    parser.add_argument("--early_stopping_min_delta", type=float, default=0.0)

    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--center_crop", action="store_true")
    parser.add_argument("--disable_placeholder_injection", action="store_true")
    parser.add_argument("--caption_prefix", type=str, default="a photo of")
    parser.add_argument("--repeats", type=int, default=100, help="How many times to repeat the dataset")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=2, help="Dataloader workers")
    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])

    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant_with_warmup",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"]
    )
    parser.add_argument("--lr_warmup_steps", type=int, default=100)
    parser.add_argument("--lr_num_cycles", type=int, default=1)

    # Absolute LR values
    parser.add_argument(
        "--lr_start",
        type=float,
        default=None,
        help="Absolute LR at start of main schedule. Overrides --lr_start_factor."
    )
    parser.add_argument(
        "--lr_end",
        type=float,
        default=None,
        help="Absolute LR at end of main schedule. Overrides --lr_end_factor."
    )
    parser.add_argument(
        "--lr_warmup_start",
        type=float,
        default=None,
        help="Absolute LR at first warmup step. Overrides --lr_warmup_start_factor."
    )

    # Relative LR factors
    parser.add_argument(
        "--lr_start_factor",
        type=float,
        default=1.0,
        help="LR multiplier at start of main schedule, relative to --learning_rate."
    )
    parser.add_argument(
        "--lr_end_factor",
        type=float,
        default=1.0,
        help="LR multiplier at end of main schedule, relative to --learning_rate."
    )
    parser.add_argument(
        "--lr_warmup_start_factor",
        type=float,
        default=0.0,
        help="LR multiplier at start of warmup, relative to --learning_rate."
    )

    parser.add_argument(
        "--lr_polynomial_power",
        type=float,
        default=1.0,
        help="Power for polynomial LR interpolation."
    )

    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--preview_steps", type=int, default=100)

    parser.add_argument("--preview_prompt", type=str, default=None)
    parser.add_argument("--preview_inference_steps", type=int, default=20)
    parser.add_argument("--preview_guidance_scale", type=float, default=7.5)

    parser.add_argument("--validation_samples_to_check", type=int, default=32)

    parser.add_argument("--enable_attention_slicing", action="store_true")
    parser.add_argument("--enable_vae_slicing", action="store_true")
    parser.add_argument("--enable_vae_tiling", action="store_true")
    parser.add_argument("--enable_xformers", action="store_true")

    args = parser.parse_args()

    trainer = TextualInversionTrainer(args)
    trainer.train()


if __name__ == "__main__":
    main()
