from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Callable, Optional

from PIL import Image

logger = logging.getLogger(__name__)


def resolve_model_path_or_cache(
    model_id_or_path: str,
    step5_dir: Optional[Path] = None,
) -> tuple[str, Optional[str]]:
    """
    Resolve model path to local models/step5 snapshot if already downloaded,
    or configure cache_dir to models/step5 so models are consistently reused and stored locally.
    """
    if Path(model_id_or_path).is_dir():
        return model_id_or_path, None

    if step5_dir is None:
        project_root = Path(__file__).resolve().parents[2]
        step5_dir = project_root / "models" / "step5"

    try:
        step5_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

    if step5_dir.exists():
        repo_slug = "models--" + model_id_or_path.replace("/", "--")
        repo_cache = step5_dir / repo_slug
        if repo_cache.exists():
            candidates = list(repo_cache.glob("**/model_index.json"))
            if candidates:
                return str(candidates[0].parent), None
        return model_id_or_path, str(step5_dir)

    return model_id_or_path, None


def run_test_inference(
    model_id_or_path: str,
    prompt: str,
    embedding_path: Optional[str] = None,
    negative_prompt: str = "blurry, low quality, distorted",
    steps: int = 20,
    guidance_scale: float = 7.5,
    seed: Optional[int] = 42,
    width: int = 512,
    height: int = 512,
    model_family: str = "sd15",
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Image.Image:
    """
    Run a lightweight standalone inference generation with an optional learned embedding.
    Automatically reuses local models cached in models/step5 and frees GPU VRAM upon completion.
    """
    import torch

    def emit(msg: str):
        if progress_callback:
            progress_callback(msg)
        logger.info(msg)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    resolved_path, cache_dir = resolve_model_path_or_cache(model_id_or_path)
    if resolved_path != model_id_or_path:
        emit(f"Found local cached model: {Path(resolved_path).name}")

    emit(f"Initializing pipeline on {device.upper()} ({dtype})...")

    pipe = None
    kwargs: dict = {"torch_dtype": dtype, "use_safetensors": True}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir

    try:
        if model_family.lower() == "sdxl":
            from diffusers import StableDiffusionXLPipeline

            pipe = StableDiffusionXLPipeline.from_pretrained(
                resolved_path,
                **kwargs,
            )
        else:
            from diffusers import StableDiffusionPipeline

            pipe = StableDiffusionPipeline.from_pretrained(
                resolved_path,
                **kwargs,
            )

        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()

        pipe.to(device)

        if embedding_path and Path(embedding_path).exists():
            emit(f"Loading learned embedding: {Path(embedding_path).name}...")
            pipe.load_textual_inversion(embedding_path)

        generator = None
        if seed is not None:
            generator = torch.Generator(device=device).manual_seed(int(seed))

        emit(f"Generating image ({steps} steps, scale {guidance_scale})...")
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=int(steps),
            guidance_scale=float(guidance_scale),
            width=int(width),
            height=int(height),
            generator=generator,
        )
        image = result.images[0]
        emit("Generation complete!")
        return image

    finally:
        if pipe is not None:
            del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
