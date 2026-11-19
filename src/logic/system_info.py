import os
import platform
import shutil
import sys
from typing import Dict, Any


def get_system_diagnostics(target_path: str = ".") -> Dict[str, Any]:
    """
    Collect comprehensive system diagnostics: OS, Python, PyTorch, GPU VRAM, and storage.
    Safe to execute in any environment (headless, non-CUDA, or CPU-only).
    """
    diagnostics: Dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "torch_version": "Not installed",
        "cuda_available": False,
        "cuda_version": "N/A",
        "gpu_count": 0,
        "gpu_name": "None",
        "gpu_vram_total_gb": 0.0,
        "gpu_vram_free_gb": 0.0,
        "gpu_vram_used_gb": 0.0,
        "gpu_vram_percent": 0.0,
        "diffusers_version": "Not installed",
        "xformers_available": False,
        "sdpa_available": False,
        "target_path": os.path.abspath(target_path if os.path.exists(target_path) else "."),
        "disk_free_gb": 0.0,
        "disk_total_gb": 0.0,
        "disk_used_gb": 0.0,
        "disk_percent": 0.0,
        "recommendation": "",
    }

    try:
        import diffusers
        diagnostics["diffusers_version"] = getattr(diffusers, "__version__", "Available")
    except Exception:
        pass

    try:
        import importlib
        importlib.import_module("xformers")
        diagnostics["xformers_available"] = True
    except Exception:
        pass

    try:
        import torch
        diagnostics["torch_version"] = torch.__version__
        diagnostics["sdpa_available"] = hasattr(torch.nn.functional, "scaled_dot_product_attention")
        if hasattr(torch, "version") and hasattr(torch.version, "cuda") and torch.version.cuda:
            diagnostics["cuda_version"] = torch.version.cuda

        if torch.cuda.is_available():
            diagnostics["cuda_available"] = True
            diagnostics["gpu_count"] = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            diagnostics["gpu_name"] = gpu_name
            try:
                cap = torch.cuda.get_device_capability(0)
                diagnostics["gpu_capability"] = f"{cap[0]}.{cap[1]}"
                if cap[0] == 6:
                    diagnostics["gpu_arch"] = "Pascal"
                elif cap[0] == 7:
                    diagnostics["gpu_arch"] = "Turing/Volta"
                elif cap[0] == 8:
                    diagnostics["gpu_arch"] = "Ampere/Ada"
                elif cap[0] >= 9:
                    diagnostics["gpu_arch"] = "Hopper/Blackwell"
            except Exception:
                pass

            props = torch.cuda.get_device_properties(0)
            tot_mem = round(props.total_memory / (1024**3), 2)
            diagnostics["gpu_vram_total_gb"] = tot_mem
            try:
                free_mem, _ = torch.cuda.mem_get_info()
                free_gb = round(free_mem / (1024**3), 2)
                diagnostics["gpu_vram_free_gb"] = free_gb
            except Exception:
                diagnostics["gpu_vram_free_gb"] = tot_mem

            used_gb = round(max(0.0, diagnostics["gpu_vram_total_gb"] - diagnostics["gpu_vram_free_gb"]), 2)
            diagnostics["gpu_vram_used_gb"] = used_gb
            if tot_mem > 0:
                diagnostics["gpu_vram_percent"] = round((used_gb / tot_mem) * 100, 1)
    except Exception:
        pass

    try:
        check_path = target_path if os.path.exists(target_path) else "."
        usage = shutil.disk_usage(check_path)
        tot_disk = round(usage.total / (1024**3), 2)
        free_disk = round(usage.free / (1024**3), 2)
        used_disk = round(max(0.0, tot_disk - free_disk), 2)
        diagnostics["disk_free_gb"] = free_disk
        diagnostics["disk_total_gb"] = tot_disk
        diagnostics["disk_used_gb"] = used_disk
        if tot_disk > 0:
            diagnostics["disk_percent"] = round((used_disk / tot_disk) * 100, 1)
    except Exception:
        pass

    # Hardware recommendation
    if diagnostics["cuda_available"]:
        vram = diagnostics["gpu_vram_total_gb"]
        gpu_name = diagnostics.get("gpu_name", "")
        is_pascal = diagnostics.get("gpu_arch") == "Pascal" or "1080" in gpu_name or "1070" in gpu_name or "1060" in gpu_name

        if is_pascal:
            diagnostics["recommendation"] = (
                f"NVIDIA Pascal GPU detected ({gpu_name}). Excellent for SD 1.5 training (11 GB VRAM). "
                "Use FP16 with attention slicing enabled. (Note: BF16 is not supported on Pascal architecture)."
            )
        elif vram >= 12.0:
            diagnostics["recommendation"] = "Ready for SD 1.5 and SDXL 1.0 training (Adequate VRAM)."
        elif vram >= 6.0:
            diagnostics["recommendation"] = (
                "Ready for SD 1.5 training. For SDXL, enable gradient checkpointing, xFormers, and mixed precision."
            )
        else:
            diagnostics["recommendation"] = (
                "Low VRAM detected (<6 GB). Training may require low batch size, attention slicing, and VAE slicing."
            )
    else:
        diagnostics["recommendation"] = (
            "CUDA not available. PyTorch will run in CPU mode (very slow). NVIDIA GPU with CUDA recommended."
        )

    return diagnostics


def free_vram_cache() -> Dict[str, Any]:
    """
    Force Python garbage collection and release PyTorch CUDA allocator cache.
    Returns dictionary with before/after memory measurements and freed space.
    """
    result: Dict[str, Any] = {
        "cuda_available": False,
        "before_free_gb": 0.0,
        "after_free_gb": 0.0,
        "freed_gb": 0.0,
        "message": "CUDA is not available.",
    }

    try:
        import gc
        import torch

        if not torch.cuda.is_available():
            return result

        result["cuda_available"] = True

        # Measure before
        try:
            free_mem_before, _ = torch.cuda.mem_get_info()
            result["before_free_gb"] = round(free_mem_before / (1024**3), 2)
        except Exception:
            pass

        # Perform cleanup
        gc.collect()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass

        # Measure after
        try:
            free_mem_after, _ = torch.cuda.mem_get_info()
            result["after_free_gb"] = round(free_mem_after / (1024**3), 2)
            freed = max(0.0, result["after_free_gb"] - result["before_free_gb"])
            result["freed_gb"] = round(freed, 2)
        except Exception:
            pass

        if result["freed_gb"] > 0:
            result["message"] = f"Successfully freed {result['freed_gb']:.2f} GB of cached VRAM."
        else:
            result["message"] = "CUDA cache emptied. VRAM was already minimized."

    except Exception as e:
        result["message"] = f"Cache cleanup encountered an error: {e}"

    return result



def format_diagnostics_report(diagnostics: Dict[str, Any]) -> str:
    """
    Format system diagnostics into a clean human-readable summary.
    """
    lines = [
        "===========================================",
        "     EmbedForgeAI System Diagnostics       ",
        "===========================================",
        f"Operating System   : {diagnostics.get('os', 'Unknown')}",
        f"Python Version     : {diagnostics.get('python', 'Unknown')}",
        f"CPU Logical Cores  : {diagnostics.get('cpu_count', 'Unknown')}",
        "-------------------------------------------",
        f"PyTorch Version    : {diagnostics.get('torch_version', 'Unknown')}",
        f"Diffusers Version  : {diagnostics.get('diffusers_version', 'Unknown')}",
        f"CUDA Available     : {'Yes' if diagnostics.get('cuda_available') else 'No'}",
        f"CUDA Runtime Build : {diagnostics.get('cuda_version', 'N/A')}",
        f"xFormers Installed : {'Yes' if diagnostics.get('xformers_available') else 'No'}",
        f"PyTorch SDPA Native : {'Yes (FlashAttention)' if diagnostics.get('sdpa_available') else 'No'}",
        "-------------------------------------------",
        f"GPU Device Count   : {diagnostics.get('gpu_count', 0)}",
        f"Primary GPU        : {diagnostics.get('gpu_name', 'None')}",
    ]

    if diagnostics.get("cuda_available"):
        lines.append(
            f"GPU VRAM           : {diagnostics.get('gpu_vram_free_gb', 0):.2f} GB free / "
            f"{diagnostics.get('gpu_vram_total_gb', 0):.2f} GB total "
            f"({diagnostics.get('gpu_vram_percent', 0)}% used)"
        )

    lines.extend([
        "-------------------------------------------",
        f"Storage Target     : {diagnostics.get('target_path', '.')}",
        f"Disk Space         : {diagnostics.get('disk_free_gb', 0):.2f} GB free / "
        f"{diagnostics.get('disk_total_gb', 0):.2f} GB total "
        f"({diagnostics.get('disk_percent', 0)}% used)",
        "-------------------------------------------",
        f"Assessment         : {diagnostics.get('recommendation', 'N/A')}",
        "===========================================",
    ])

    return "\n".join(lines)


def open_folder_in_file_manager(folder_path: str) -> bool:
    """
    Open the given directory in the host OS native file manager (Explorer, Finder, or Linux file manager).
    Returns True if launched successfully, False otherwise.
    """
    if not folder_path or not os.path.exists(folder_path):
        return False

    abs_path = os.path.abspath(folder_path)
    try:
        if sys.platform == "win32":
            os.startfile(abs_path)
        elif sys.platform == "darwin":
            import subprocess
            subprocess.run(["open", abs_path], check=False)
        else:
            import subprocess
            subprocess.run(["xdg-open", abs_path], check=False)
        return True
    except Exception as e:
        print(f"Could not open folder in file manager: {e}")
        return False


def load_dotenv_if_present(env_path: str = ".env") -> Dict[str, str]:
    """
    Safely load key-value pairs from a .env file into os.environ.
    Ignores comments, empty lines, and preserves existing environment variables.
    Does not execute shell commands or require external dependencies.
    """
    loaded: Dict[str, str] = {}
    if not os.path.exists(env_path):
        return loaded

    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip().strip("'\"")
                    if key and key not in os.environ:
                        os.environ[key] = val
                        loaded[key] = val
    except Exception as e:
        print(f"Warning: Could not parse .env file: {e}")

    return loaded

