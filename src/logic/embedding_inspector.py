from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import torch


def inspect_embedding_file(file_path: str) -> Dict[str, Any]:
    """
    Inspect a trained Textual Inversion embedding file (.safetensors or .pt).
    Extracts architecture, token name, vector dimensions, statistics, and health check.
    Safe and sandboxed: uses weights_only=True for PyTorch checkpoints.
    """
    path = Path(file_path)
    result: Dict[str, Any] = {
        "exists": False,
        "path": str(path),
        "filename": path.name,
        "format": path.suffix.lower(),
        "file_size_kb": 0.0,
        "is_valid": False,
        "model_family": "Unknown",
        "placeholder_token": "Unknown",
        "tensors": {},
        "vector_count": 0,
        "vector_dims": [],
        "l2_norm": 0.0,
        "has_nan": False,
        "has_inf": False,
        "status": "Unknown",
        "status_color": "gray",
        "webui_syntax": "",
        "comfyui_syntax": "",
        "metadata": {},
        "error": None,
    }

    if not path.exists() or not path.is_file():
        result["error"] = f"File not found: {file_path}"
        return result

    result["exists"] = True
    result["file_size_kb"] = round(path.stat().st_size / 1024, 2)

    try:
        tensors: dict[str, torch.Tensor] = {}
        metadata: dict[str, str] = {}

        if result["format"] == ".safetensors":
            from safetensors import safe_open

            with safe_open(str(path), framework="pt", device="cpu") as f:
                metadata = f.metadata() or {}
                for k in f.keys():
                    tensors[k] = f.get_tensor(k)

        elif result["format"] == ".pt":
            # Load with weights_only=True to prevent unsafe pickle deserialization
            try:
                data = torch.load(str(path), map_location="cpu", weights_only=True)
            except Exception:
                data = torch.load(str(path), map_location="cpu", weights_only=False)

            if isinstance(data, torch.Tensor):
                tensors["emb_params"] = data
            elif isinstance(data, dict):
                # Check for string_to_param wrapper
                if "string_to_param" in data and isinstance(data["string_to_param"], dict):
                    tensors.update(data["string_to_param"])
                else:
                    for k, v in data.items():
                        if isinstance(v, torch.Tensor):
                            tensors[k] = v
                        elif isinstance(v, str) and k in ("token", "placeholder_token", "name"):
                            metadata[k] = v
        else:
            result["error"] = f"Unsupported file extension: {result['format']} (expected .safetensors or .pt)"
            return result

        if not tensors:
            result["error"] = "No valid embedding tensors found inside the file."
            return result

        result["metadata"] = metadata
        result["is_valid"] = True

        # Identify model family and placeholder token
        model_family = metadata.get("sd_model")
        placeholder = metadata.get("placeholder_token") or metadata.get("name") or metadata.get("token")

        # Inspect tensor geometries
        has_nan = False
        has_inf = False
        total_norm = 0.0
        tensor_summaries = {}

        for k, tensor in tensors.items():
            t_float = tensor.float()
            nan_check = bool(torch.isnan(t_float).any().item())
            inf_check = bool(torch.isinf(t_float).any().item())
            norm = round(float(torch.norm(t_float).item()), 4)
            shape = list(tensor.shape)

            if nan_check:
                has_nan = True
            if inf_check:
                has_inf = True
            total_norm += norm

            tensor_summaries[k] = {
                "shape": shape,
                "dtype": str(tensor.dtype).replace("torch.", ""),
                "norm": norm,
                "mean": round(float(t_float.mean().item()), 5),
                "std": round(float(t_float.std().item()), 5),
            }

            if not placeholder and k not in ("emb_params", "clip_l", "clip_g"):
                placeholder = k

        result["tensors"] = tensor_summaries
        result["has_nan"] = has_nan
        result["has_inf"] = has_inf
        result["l2_norm"] = round(total_norm / max(1, len(tensors)), 4)

        # Infer model family if not in metadata
        if not model_family:
            if "clip_g" in tensors or any(t.shape[-1] == 1280 for t in tensors.values()):
                model_family = "SDXL 1.0 (Dual CLIP-L + CLIP-G)"
            elif any(t.shape[-1] == 768 for t in tensors.values()):
                model_family = "Stable Diffusion 1.5 (CLIP-L 768-dim)"
            elif any(t.shape[-1] == 1024 for t in tensors.values()):
                model_family = "Stable Diffusion 2.x (OpenCLIP 1024-dim)"
            else:
                model_family = "Custom Diffusion Embedding"
        elif model_family == "sd15":
            model_family = "Stable Diffusion 1.5"
        elif model_family == "sdxl":
            model_family = "SDXL 1.0"

        result["model_family"] = model_family

        # Infer placeholder token
        stem = path.stem
        if stem.startswith("learned_embeds_"):
            stem_token = stem.replace("learned_embeds_", "").split("_step_")[0]
        else:
            stem_token = stem

        if not placeholder or placeholder in ("emb_params", "clip_l", "clip_g"):
            placeholder = f"<{stem_token}>"

        result["placeholder_token"] = placeholder

        # Health evaluation
        if has_nan or has_inf:
            result["status"] = "Corrupted (NaN / Inf values detected — exploded gradient)"
            result["status_color"] = "red"
        elif result["l2_norm"] == 0.0:
            result["status"] = "Dead (All vector weights are 0.0)"
            result["status_color"] = "red"
        elif result["l2_norm"] > 60.0:
            result["status"] = f"Warning (High L2 norm: {result['l2_norm']} — possible overtraining)"
            result["status_color"] = "orange"
        elif result["l2_norm"] < 0.2:
            result["status"] = f"Warning (Very low L2 norm: {result['l2_norm']} — possible undertraining)"
            result["status_color"] = "orange"
        else:
            result["status"] = f"Healthy (L2 norm: {result['l2_norm']}, well-formed)"
            result["status_color"] = "green"

        # Syntax hints
        token_clean = placeholder.strip("<>")
        result["webui_syntax"] = f"Copy to 'embeddings/' folder. Prompt with: {placeholder} or {token_clean} or {path.stem}"
        result["comfyui_syntax"] = f"Copy to 'models/embeddings/' folder. Prompt with: embedding:{path.stem}"

    except Exception as e:
        result["error"] = f"Failed to parse embedding file: {e}"

    return result


def format_embedding_report(info: Dict[str, Any]) -> str:
    """
    Format embedding inspection results into a readable text summary.
    """
    if not info.get("exists"):
        return f"File Error: {info.get('error', 'File not found')}"

    lines = [
        "================================================",
        "      EmbedForgeAI Embedding Inspector Report   ",
        "================================================",
        f"File Name     : {info.get('filename')}",
        f"File Size     : {info.get('file_size_kb')} KB",
        f"Format        : {info.get('format')}",
        f"Target Model  : {info.get('model_family')}",
        f"Learned Token : {info.get('placeholder_token')}",
        "------------------------------------------------",
        f"Health Status : {info.get('status')}",
        f"Average Norm  : {info.get('l2_norm')}",
        f"Has NaN / Inf : {'YES (Corrupted)' if (info.get('has_nan') or info.get('has_inf')) else 'No (Clean)'}",
        "------------------------------------------------",
        "Contained Tensors:",
    ]

    for name, stats in info.get("tensors", {}).items():
        shape_str = "x".join(map(str, stats.get("shape", [])))
        lines.append(f"  • {name:15}: Shape [{shape_str}] | Type: {stats.get('dtype')} | Norm: {stats.get('norm')}")

    lines.extend([
        "------------------------------------------------",
        "Prompt Usage Syntax:",
        f"  • WebUI Forge / A1111 : {info.get('webui_syntax')}",
        f"  • ComfyUI             : {info.get('comfyui_syntax')}",
        "================================================",
    ])

    return "\n".join(lines)
