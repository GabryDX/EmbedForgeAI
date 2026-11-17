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
        "torch_version": "Not installed",
        "cuda_available": False,
        "gpu_name": "None",
        "gpu_vram_total_gb": 0.0,
        "gpu_vram_free_gb": 0.0,
        "disk_free_gb": 0.0,
        "disk_total_gb": 0.0,
    }

    try:
        import torch
        diagnostics["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            diagnostics["cuda_available"] = True
            diagnostics["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            diagnostics["gpu_vram_total_gb"] = round(props.total_memory / (1024**3), 2)
            try:
                free_mem, _ = torch.cuda.mem_get_info()
                diagnostics["gpu_vram_free_gb"] = round(free_mem / (1024**3), 2)
            except Exception:
                diagnostics["gpu_vram_free_gb"] = diagnostics["gpu_vram_total_gb"]
    except Exception:
        pass

    try:
        check_path = target_path if os.path.exists(target_path) else "."
        usage = shutil.disk_usage(check_path)
        diagnostics["disk_free_gb"] = round(usage.free / (1024**3), 2)
        diagnostics["disk_total_gb"] = round(usage.total / (1024**3), 2)
    except Exception:
        pass

    return diagnostics


def format_diagnostics_report(diagnostics: Dict[str, Any]) -> str:
    """
    Format system diagnostics into a clean human-readable summary.
    """
    lines = [
        "=== System & Environment Diagnostics ===",
        f"Operating System : {diagnostics.get('os', 'Unknown')}",
        f"Python Version   : {diagnostics.get('python', 'Unknown')}",
        f"PyTorch Version  : {diagnostics.get('torch_version', 'Unknown')}",
        f"CUDA Available   : {'Yes' if diagnostics.get('cuda_available') else 'No'}",
        f"GPU Device       : {diagnostics.get('gpu_name', 'None')}",
    ]

    if diagnostics.get("cuda_available"):
        lines.append(
            f"GPU VRAM         : {diagnostics.get('gpu_vram_free_gb', 0)} GB free / "
            f"{diagnostics.get('gpu_vram_total_gb', 0)} GB total"
        )

    lines.append(
        f"Disk Space       : {diagnostics.get('disk_free_gb', 0)} GB free / "
        f"{diagnostics.get('disk_total_gb', 0)} GB total"
    )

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

