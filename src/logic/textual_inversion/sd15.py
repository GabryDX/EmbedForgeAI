import argparse
import logging
import os
from glob import glob

import torch
from diffusers import StableDiffusionPipeline

try:
    from .training_utils import CaptionedImageDataset
    from .common import BaseTextualInversionTrainer
except ImportError:
    from training_utils import CaptionedImageDataset
    from common import BaseTextualInversionTrainer


class SD15TextualInversionTrainer(BaseTextualInversionTrainer):
    model_family = "sd15"

    def _load_pretrained_model(self):
        model_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
            "models",
            "step5",
        )
        os.makedirs(model_dir, exist_ok=True)
        pretrained = self.args.pretrained_model_name_or_path

        if os.path.isdir(pretrained):
            return pretrained

        # HuggingFace cache directory for this specific model repository
        repo_slug = "models--" + pretrained.replace("/", "--")
        repo_cache_dir = os.path.join(model_dir, repo_slug)

        candidates = glob(os.path.join(repo_cache_dir, "**", "model_index.json"), recursive=True)
        if not candidates:
            logging.info(f"Downloading model {pretrained} to {model_dir}...")
            _ = StableDiffusionPipeline.from_pretrained(
                pretrained,
                torch_dtype=self.weight_dtype,
                cache_dir=model_dir,
            )
            candidates = glob(os.path.join(repo_cache_dir, "**", "model_index.json"), recursive=True)

        if not candidates:
            # Fallback: check direct model_dir in case it was unpacked directly
            candidates = glob(os.path.join(model_dir, "**", "model_index.json"), recursive=True)

        if not candidates:
            raise FileNotFoundError(f"Could not find model_index.json for {pretrained} under {model_dir}")

        return os.path.dirname(candidates[0])


    def load_pipeline(self):
        model_path = self._load_pretrained_model()

        # Load safely in FP32 first
        pipe = StableDiffusionPipeline.from_pretrained(
            model_path,
            torch_dtype=torch.float32,
            safety_checker=None,
            requires_safety_checker=False,
        ).to(self.device)

        # Cast only frozen, heavy modules to lower precision
        if self.args.mixed_precision == "fp16":
            pipe.vae.to(device=self.device, dtype=torch.float16)
            pipe.unet.to(device=self.device, dtype=torch.float16)
            pipe.text_encoder.to(device=self.device, dtype=torch.float32)

        elif self.args.mixed_precision == "bf16":
            pipe.vae.to(device=self.device, dtype=torch.bfloat16)
            pipe.unet.to(device=self.device, dtype=torch.bfloat16)
            pipe.text_encoder.to(device=self.device, dtype=torch.float32)

        else:
            pipe.vae.to(device=self.device, dtype=torch.float32)
            pipe.unet.to(device=self.device, dtype=torch.float32)
            pipe.text_encoder.to(device=self.device, dtype=torch.float32)

        logging.info(
            "Loaded model family: SD1.5-compatible | vae=%s | unet=%s | text_encoder=%s",
            pipe.vae.dtype,
            pipe.unet.dtype,
            pipe.text_encoder.dtype,
        )
        return pipe

    def freeze_base_models(self):
        self.tokenizer = self.pipe.tokenizer
        self.text_encoder = self.pipe.text_encoder

        # Ensure text encoder remains FP32 for stable embedding training
        self.text_encoder.to(device=self.device, dtype=torch.float32)

        self.vae.requires_grad_(False)
        self.unet.requires_grad_(False)
        self.text_encoder.requires_grad_(False)

        self.vae.eval()
        self.unet.eval()
        self.text_encoder.eval()

        # Enable gradient checkpointing on UNet to dramatically reduce activation memory during backprop
        if hasattr(self.unet, "enable_gradient_checkpointing"):
            self.unet.enable_gradient_checkpointing()

    def setup_embeddings(self):
        if self.args.placeholder_token not in self.tokenizer.get_vocab():
            num_added = self.tokenizer.add_tokens([self.args.placeholder_token])
            if num_added == 0:
                raise ValueError(f"Failed to add placeholder token: {self.args.placeholder_token}")
            self.text_encoder.resize_token_embeddings(len(self.tokenizer))
            logging.info(f"Added placeholder token {self.args.placeholder_token} to tokenizer.")

        self.token_id = self.tokenizer.convert_tokens_to_ids(self.args.placeholder_token)
        if self.token_id == self.tokenizer.unk_token_id:
            raise ValueError(f"Placeholder token mapped to unk token: {self.args.placeholder_token}")

        self.embedding_layer = self.text_encoder.get_input_embeddings()

        # Important: keep trainable embedding weights in FP32
        with torch.no_grad():
            self.embedding_layer.weight.data = self.embedding_layer.weight.data.float()

        self.embedding_layer.weight.requires_grad_(True)

        if self.args.initializer_token:
            init_ids = self.tokenizer.encode(self.args.initializer_token, add_special_tokens=False)
            if len(init_ids) != 1:
                raise ValueError("--initializer_token must map to exactly one token.")
            init_token_id = init_ids[0]

            with torch.no_grad():
                self.embedding_layer.weight[self.token_id] = (
                    self.embedding_layer.weight[init_token_id].detach().clone()
                )

        self.original_embeddings = self.embedding_layer.weight.detach().clone()

    def build_base_dataset(self):
        return CaptionedImageDataset(
            self.args.dataset_dir,
            self.tokenizer,
            self.args.placeholder_token,
            size=self.args.resolution,
            center_crop=self.args.center_crop,
            ensure_placeholder=not self.args.disable_placeholder_injection,
            caption_prefix=self.args.caption_prefix,
        )

    def validate_dataset_token_usage(self):
        found_count = 0
        checked = min(len(self.base_dataset), self.args.validation_samples_to_check)

        for i in range(checked):
            sample = self.base_dataset[i]
            input_ids = sample["input_ids"]
            contains = (input_ids == self.token_id).any().item() if isinstance(input_ids, torch.Tensor) else (self.token_id in input_ids)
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

    def get_trainable_embedding_params(self):
        return [self.embedding_layer.weight]

    def zero_non_placeholder_grads(self):
        grad = self.embedding_layer.weight.grad
        if grad is not None:
            token_grad = grad[self.token_id].detach().clone()
            grad.zero_()
            grad[self.token_id] = token_grad

    def restore_non_placeholder_embeddings(self):
        with torch.no_grad():
            token_weight = self.embedding_layer.weight[self.token_id].detach().clone()
            self.embedding_layer.weight.copy_(self.original_embeddings.to(self.embedding_layer.weight.device))
            self.embedding_layer.weight[self.token_id] = token_weight

    def forward_model(self, batch, noisy_latents, timesteps):
        input_ids = batch["input_ids"].to(self.device, non_blocking=True)
        encoder_hidden_states = self.text_encoder(input_ids)[0]
        return self.unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
        ).sample

    def save_embedding(self, global_step=None):
        learned_embedding = self.embedding_layer.weight[self.token_id].detach().cpu()
        token_name = self._safe_token_name()

        if global_step is None:
            filename = f"learned_embeds_{token_name}.pt"
        elif str(global_step) == "best":
            filename = f"learned_embeds_{token_name}_best.pt"
        else:
            filename = f"learned_embeds_{token_name}_step_{global_step}.pt"
        save_path = os.path.join(self.embeddings_dir, filename)

        torch.save({self.args.placeholder_token: learned_embedding}, save_path)
        logging.info(f"Learned embedding saved to {save_path}")

        # Also export as .safetensors (compatible with ComfyUI, Automatic1111/Forge, InvokeAI)
        try:
            import safetensors.torch
            if global_step is None:
                st_filename = f"learned_embeds_{token_name}.safetensors"
            elif str(global_step) == "best":
                st_filename = f"learned_embeds_{token_name}_best.safetensors"
            else:
                st_filename = f"learned_embeds_{token_name}_step_{global_step}.safetensors"
            st_path = os.path.join(self.embeddings_dir, st_filename)
            emb_tensor = learned_embedding.contiguous()
            tensors_dict = {
                "emb_params": emb_tensor,
                self.args.placeholder_token: emb_tensor.clone(),
            }
            metadata = {
                "format": "pt",
                "name": token_name,
                "sd_model": "sd15",
                "placeholder_token": self.args.placeholder_token,
            }
            safetensors.torch.save_file(tensors_dict, st_path, metadata=metadata)
            logging.info(f"Safetensors embedding saved to {st_path}")
        except Exception as e:
            logging.warning(f"Could not save .safetensors embedding: {e}")

        return save_path

    def save_final_artifacts(self):
        save_path = self.save_embedding(global_step=None)
        self.tokenizer.save_pretrained(self.args.output_dir)
        logging.info(f"Tokenizer saved to {self.args.output_dir}")
        return save_path

    def get_metadata_extra(self):
        return {
            "placeholder_token": self.args.placeholder_token,
            "placeholder_token_id": int(self.token_id),
        }


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Train a textual inversion embedding for Stable Diffusion 1.5")

    parser.add_argument("--dataset_dir", type=str, required=True, help="Path to folder with images and optional .txt captions")
    parser.add_argument("--output_dir", type=str, default="output_embedding", help="Where to save the learned embedding")
    parser.add_argument("--pretrained_model_name_or_path", type=str, default="runwayml/stable-diffusion-v1-5", help="Base model path or Hugging Face model ID")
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
    parser.add_argument("--repeats", type=int, default=100)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])

    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant_with_warmup",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"]
    )
    parser.add_argument("--lr_warmup_steps", type=int, default=100)
    parser.add_argument("--lr_num_cycles", type=int, default=1)
    parser.add_argument("--lr_start", type=float, default=None)
    parser.add_argument("--lr_end", type=float, default=None)
    parser.add_argument("--lr_warmup_start", type=float, default=None)
    parser.add_argument("--lr_start_factor", type=float, default=1.0)
    parser.add_argument("--lr_end_factor", type=float, default=1.0)
    parser.add_argument("--lr_warmup_start_factor", type=float, default=0.0)
    parser.add_argument("--lr_polynomial_power", type=float, default=1.0)

    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument(
        "--save_best_on_improve",
        action="store_true",
        help="Automatically save best checkpoint whenever smoothed loss improves",
    )
    parser.add_argument("--preview_steps", type=int, default=100)

    parser.add_argument("--preview_prompt", type=str, default=None)
    parser.add_argument("--preview_inference_steps", type=int, default=20)
    parser.add_argument("--preview_guidance_scale", type=float, default=7.5)

    parser.add_argument("--validation_samples_to_check", type=int, default=32)

    parser.add_argument("--enable_attention_slicing", action="store_true")
    parser.add_argument("--enable_vae_slicing", action="store_true")
    parser.add_argument("--enable_vae_tiling", action="store_true")
    parser.add_argument("--enable_xformers", action="store_true")
    parser.add_argument("--cache_latents", action="store_true", default=True, help="Pre-cache VAE latents for maximum speed")
    parser.add_argument("--no_cache_latents", dest="cache_latents", action="store_false", help="Disable VAE latent pre-caching")

    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    trainer = SD15TextualInversionTrainer(args)
    trainer.train()


if __name__ == "__main__":
    main()
