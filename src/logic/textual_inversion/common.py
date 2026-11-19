import json
import logging
import math
import os
from collections import deque
from contextlib import nullcontext
from datetime import datetime, timezone

import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm
from diffusers import DDPMScheduler

# Import shared training utilities
try:
    from .training_utils import (
        get_lr_lambda,
        resolve_lr_values,
        set_seed,
        RepeatedDataset,
    )
except ImportError:
    from training_utils import (
        get_lr_lambda,
        resolve_lr_values,
        set_seed,
        RepeatedDataset,
    )


class BaseTextualInversionTrainer:
    model_family = "base"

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
        self._setup_precision()

        logging.info("Loading diffusion pipeline...")
        self.pipe = self.load_pipeline()

        self._enable_memory_optimizations()

        self.vae = self.pipe.vae
        self.unet = self.pipe.unet
        self.noise_scheduler = DDPMScheduler.from_config(self.pipe.scheduler.config)

        self.freeze_base_models()
        self.setup_embeddings()

        self.trainable_params = list(self.get_trainable_embedding_params())
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_grad_scaler)

        self.base_dataset = self.build_base_dataset()
        if len(self.base_dataset) == 0:
            raise ValueError(f"No training samples found in dataset_dir={args.dataset_dir}")

        self.dataset = RepeatedDataset(self.base_dataset, repeats=args.repeats)
        self.validate_dataset_token_usage()

        self.latent_cache = None
        if getattr(args, "cache_latents", True):
            try:
                self._precache_latents()
            except Exception as e:
                logging.warning(f"Could not pre-cache latents (falling back to on-the-fly): {e}")
                self.latent_cache = None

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

        optimizer_kwargs = {
            "lr": args.learning_rate,
            "betas": (args.adam_beta1, args.adam_beta2),
            "weight_decay": args.weight_decay,
            "eps": args.adam_epsilon,
        }
        if self.device.type == "cuda":
            import inspect
            if "fused" in inspect.signature(torch.optim.AdamW).parameters:
                try:
                    self.optimizer = torch.optim.AdamW(self.trainable_params, fused=True, **optimizer_kwargs)
                    logging.info("Enabled fused AdamW optimizer on CUDA.")
                except Exception as ex:
                    logging.warning(f"Could not initialize fused AdamW (fallback to standard): {ex}")
                    self.optimizer = torch.optim.AdamW(self.trainable_params, **optimizer_kwargs)
            else:
                self.optimizer = torch.optim.AdamW(self.trainable_params, **optimizer_kwargs)
        else:
            self.optimizer = torch.optim.AdamW(self.trainable_params, **optimizer_kwargs)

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

        self.loss_ema = None
        self.loss_window = deque(maxlen=getattr(args, "loss_window_size", 20))
        self.loss_ema_beta = getattr(args, "loss_ema_beta", 0.95)

        self.save_metadata()

    def _setup_precision(self):
        if self.device.type == "cuda":
            # Dynamically adapt CUDA backend behavior based on detected VRAM headroom
            has_high_vram = False
            is_ampere_or_newer = False
            vram_gb = 0.0
            try:
                props = torch.cuda.get_device_properties(self.device)
                vram_gb = props.total_memory / (1024**3)
                # Only enable cuDNN benchmark on GPUs with abundant VRAM headroom (>= 15.5 GB, e.g. RTX 3090/4090/A100).
                # On 6-12 GB cards (e.g. GTX 1080 Ti), cuDNN benchmark tries to allocate multi-gigabyte workspaces
                # triggering CUDACachingAllocator OOM warnings and PCIe memory thrashing.
                has_high_vram = vram_gb >= 15.5
                cap = torch.cuda.get_device_capability(self.device)
                is_ampere_or_newer = cap[0] >= 8
            except Exception:
                has_high_vram = False

            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.benchmark = has_high_vram
                torch.backends.cudnn.allow_tf32 = is_ampere_or_newer

            # Enable TensorFloat-32 for faster matrix multiplications on Ampere+ architectures (RTX 30xx/40xx)
            if is_ampere_or_newer and hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
                torch.backends.cuda.matmul.allow_tf32 = True

            logging.info(
                f"Configured CUDA hardware backend (VRAM: {vram_gb:.1f} GB): "
                f"cudnn.benchmark={has_high_vram}, allow_tf32={is_ampere_or_newer}"
            )

            if self.args.mixed_precision == "fp16":
                self.weight_dtype = torch.float16
                self.amp_dtype = torch.float16
                self.use_amp = True
                self.use_grad_scaler = True
            elif self.args.mixed_precision == "bf16":
                self.weight_dtype = torch.bfloat16
                self.amp_dtype = torch.bfloat16
                self.use_amp = True
                self.use_grad_scaler = False
            else:
                self.weight_dtype = torch.float32
                self.amp_dtype = None
                self.use_amp = False
                self.use_grad_scaler = False
        else:
            self.weight_dtype = torch.float32
            self.amp_dtype = None
            self.use_amp = False
            self.use_grad_scaler = False

    def _try_enable(self, enabled, fn, success_msg, failure_msg):
        if not enabled:
            return
        try:
            fn()
            logging.info(success_msg)
        except Exception as e:
            logging.warning(f"{failure_msg}: {e}")

    def _enable_memory_optimizations(self):
        self._try_enable(
            self.args.enable_attention_slicing,
            self.pipe.enable_attention_slicing,
            "Enabled attention slicing",
            "Could not enable attention slicing",
        )
        self._try_enable(
            self.args.enable_vae_slicing,
            self.pipe.vae.enable_slicing,
            "Enabled VAE slicing",
            "Could not enable VAE slicing",
        )
        self._try_enable(
            self.args.enable_vae_tiling,
            self.pipe.vae.enable_tiling,
            "Enabled VAE tiling",
            "Could not enable VAE tiling",
        )
        self._try_enable(
            self.args.enable_xformers,
            self.pipe.enable_xformers_memory_efficient_attention,
            "Enabled xformers memory efficient attention",
            "Could not enable xformers",
        )

    def _precache_latents(self):
        """
        Encode all unique images in base_dataset into VAE latents once prior to training.
        Eliminates per-step VAE encoding overhead, saving 25-35% computation time.
        """
        logging.info("Pre-caching VAE latents for training dataset...")
        self.latent_cache = {}
        with torch.no_grad():
            for idx in range(len(self.base_dataset)):
                sample = self.base_dataset[idx]
                pixel_values = sample["pixel_values"].unsqueeze(0).to(
                    self.device,
                    dtype=self.pipe.vae.dtype,
                )
                latents = self.pipe.vae.encode(pixel_values).latent_dist.sample()
                latents = (latents * self.pipe.vae.config.scaling_factor).squeeze(0).cpu()
                self.latent_cache[sample["image_path"]] = latents
        logging.info(f"Pre-cached {len(self.latent_cache)} VAE latent representations.")

    def _safe_token_name(self):
        token = self.args.placeholder_token or "token"
        token = token.strip().strip("<>")
        safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in token)
        return safe or "token"

    def _autocast_context(self):
        if self.use_amp:
            return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype)
        return nullcontext()

    def _emit_log(self, callbacks, call_cb, msg, level="info"):
        call_cb("on_log", msg, level)
        if "on_log" not in callbacks:
            log_fn = getattr(logging, level, logging.info)
            log_fn(msg)

    def _optimizer_step(self):
        if self.use_grad_scaler:
            self.scaler.unscale_(self.optimizer)
            if self.args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.trainable_params, self.args.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            if self.args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.trainable_params, self.args.max_grad_norm)
            self.optimizer.step()

    def _update_smoothed_loss(self, raw_loss):
        self.loss_window.append(raw_loss)

        if self.loss_ema is None:
            self.loss_ema = raw_loss
        else:
            self.loss_ema = self.loss_ema_beta * self.loss_ema + (1.0 - self.loss_ema_beta) * raw_loss

        window_avg = sum(self.loss_window) / len(self.loss_window)
        return self.loss_ema, window_avg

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
            save_path = os.path.join(self.previews_dir, f"preview_step_{global_step}.png")
            image.save(save_path)

            call_cb("on_image", image, global_step)
            logging.info(f"Saved preview image to {save_path}")
        except Exception as e:
            call_cb("on_log", f"Image error: {e}", "error")
            logging.error(f"Image error: {e}")

    def save_metadata(self):
        metadata = {
            **vars(self.args),
            "device": str(self.device),
            "torch_dtype": str(self.weight_dtype),
            "model_family": self.model_family,
            "base_dataset_size": len(self.base_dataset),
            "effective_dataset_size": len(self.dataset),
            "repeats": self.args.repeats,
            "num_update_steps_per_epoch": self.num_update_steps_per_epoch,
            "num_trainable_parameters": int(
                sum(p.numel() for p in self.trainable_params if p.requires_grad)
            ),
            "model_name_or_path": self.args.pretrained_model_name_or_path,
            "resolved_learning_rate": getattr(self, "lr_config", None),
            "loss_ema_beta": self.loss_ema_beta,
            "loss_window_size": self.loss_window.maxlen,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        metadata.update(self.get_metadata_extra())

        save_path = os.path.join(self.args.output_dir, "training_metadata.json")
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        logging.info(f"Saved metadata to {save_path}")

    def train(self, callbacks=None, should_stop=None):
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
            best_smoothed_loss = float("inf")
            early_stop_counter = 0

            self.optimizer.zero_grad(set_to_none=True)
            progress_bar = tqdm(total=self.args.max_train_steps, desc=f"Training ({self.model_family})")
            while global_step < self.args.max_train_steps and not should_stop():
                for batch in self.dataloader:
                    if should_stop() or global_step >= self.args.max_train_steps:
                        break


                    if getattr(self, "latent_cache", None):
                        latents = torch.stack(
                            [self.latent_cache[p] for p in batch["image_path"]]
                        ).to(self.device, dtype=self.weight_dtype, non_blocking=True)
                    else:
                        pixel_values = batch["pixel_values"].to(
                            self.device,
                            dtype=self.pipe.vae.dtype,
                            non_blocking=True,
                        )
                        with torch.no_grad():
                            latents = self.pipe.vae.encode(pixel_values).latent_dist.sample()
                            latents = latents * self.pipe.vae.config.scaling_factor

                    noise = torch.randn_like(latents)
                    bsz = latents.shape[0]
                    timesteps = torch.randint(
                        0,
                        self.noise_scheduler.config.num_train_timesteps,
                        (bsz,),
                        device=self.device,
                    ).long()

                    noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

                    with self._autocast_context():
                        noise_pred = self.forward_model(batch, noisy_latents, timesteps)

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
                    if accum_step % self.args.gradient_accumulation_steps != 0:
                        continue

                    self.zero_non_placeholder_grads()
                    self._optimizer_step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.restore_non_placeholder_embeddings()

                    global_step += 1
                    progress_bar.update(1)
                    call_cb("on_progress", global_step, self.args.max_train_steps)

                    raw_loss = loss.item() * self.args.gradient_accumulation_steps
                    ema_loss, window_avg_loss = self._update_smoothed_loss(raw_loss)
                    current_lr = self.lr_scheduler.get_last_lr()[0]

                    call_cb("on_loss", global_step, ema_loss)
                    call_cb("on_raw_loss", global_step, raw_loss)

                    track_best = (self.args.early_stopping_patience > 0) or getattr(self.args, "save_best_on_improve", False)
                    if track_best:
                        improved = ema_loss < (best_smoothed_loss - getattr(self.args, "early_stopping_min_delta", 0.0))
                        if improved:
                            best_smoothed_loss = ema_loss
                            early_stop_counter = 0

                            if getattr(self.args, "save_best_on_improve", False):
                                self.save_embedding(global_step="best")
                        else:
                            early_stop_counter += 1

                        if self.args.early_stopping_patience > 0 and early_stop_counter >= self.args.early_stopping_patience:
                            self._emit_log(
                                callbacks,
                                call_cb,
                                f"Early stopping triggered at step {global_step}. "
                                f"Best smoothed loss={best_smoothed_loss:.6f}, current smoothed loss={ema_loss:.6f}",
                                "warning",
                            )
                            global_step = self.args.max_train_steps
                            break

                    if global_step % self.args.logging_steps == 0:
                        self._emit_log(
                            callbacks,
                            call_cb,
                            (
                                f"Step {global_step}: "
                                f"raw_loss={raw_loss:.6f}, "
                                f"ema_loss={ema_loss:.6f}, "
                                f"window_avg={window_avg_loss:.6f}, "
                                f"lr={current_lr:.8f}"
                            ),
                            "info",
                        )

                    if self.args.save_steps > 0 and global_step % self.args.save_steps == 0:
                        self.save_embedding(global_step=global_step)

                    if self.args.preview_steps > 0 and global_step % self.args.preview_steps == 0:
                        self._save_preview(global_step, call_cb)

            progress_bar.close()

            if should_stop():
                self._emit_log(callbacks, call_cb, "Training stopped by user.", "warning")
                call_cb("on_status", "Training Stopped.")
                return

            call_cb("on_status", "Saving embedding...")
            final_path = self.save_final_artifacts()

            self._emit_log(callbacks, call_cb, f"Final embedding saved to {final_path}", "info")
            self._emit_log(callbacks, call_cb, "Training complete.", "info")
            call_cb("on_status", "Training Complete.")
            call_cb("on_complete")


        except Exception as e:
            self._emit_log(callbacks, call_cb, f"Error: {e}", "error")
            if "on_log" not in callbacks:
                logging.exception("Training failed")
            call_cb("on_error", traceback.format_exc())
            raise

    # Abstract-ish methods to implement in subclasses
    def load_pipeline(self):
        raise NotImplementedError

    def freeze_base_models(self):
        raise NotImplementedError

    def setup_embeddings(self):
        raise NotImplementedError

    def build_base_dataset(self):
        raise NotImplementedError

    def validate_dataset_token_usage(self):
        raise NotImplementedError

    def get_trainable_embedding_params(self):
        raise NotImplementedError

    def zero_non_placeholder_grads(self):
        """Zero out gradients for all token embeddings except the placeholder token(s)."""
        pass

    def restore_non_placeholder_embeddings(self):
        raise NotImplementedError

    def forward_model(self, batch, noisy_latents, timesteps):
        raise NotImplementedError

    def save_embedding(self, global_step=None):
        raise NotImplementedError

    def save_final_artifacts(self):
        raise NotImplementedError

    def get_metadata_extra(self):
        return {}
