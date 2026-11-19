from __future__ import annotations

import threading
import tkinter as tk
from tkinter import ttk
from typing import Any, Dict, Optional

from src.logic.system_info import format_diagnostics_report, get_system_diagnostics

_active_dialog: Optional[SystemDiagnosticsDialog] = None


class SystemDiagnosticsDialog(tk.Toplevel):
    """
    Non-blocking, modern System & GPU Diagnostics window.
    Executes hardware/CUDA inspection in a background thread to prevent UI freezing.
    """

    def __init__(self, parent: tk.Misc, target_path: str = "."):
        super().__init__(parent)
        self.target_path = target_path
        self._diagnostics_data: Dict[str, Any] = {}
        self._is_loading = False

        self.title("System & Hardware Diagnostics")
        self.geometry("800x940")
        self.minsize(640, 520)
        self.resizable(True, True)

        self._center_relative_to_parent(parent)
        self._setup_ui()
        self.start_scan()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _center_relative_to_parent(self, parent: tk.Misc):
        try:
            self.update_idletasks()
            pw = parent.winfo_width()
            ph = parent.winfo_height()
            px = parent.winfo_rootx()
            py = parent.winfo_rooty()

            w = 800
            h = 940
            x = px + max(0, (pw - w) // 2)
            y = py + max(0, (ph - h) // 2)
            self.geometry(f"{w}x{h}+{x}+{y}")
        except Exception:
            pass

    def _setup_ui(self):
        self.main_container = ttk.Frame(self, padding="15")
        self.main_container.pack(fill=tk.BOTH, expand=True)

        # Header title
        header_frame = ttk.Frame(self.main_container)
        header_frame.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(
            header_frame,
            text="System & GPU Diagnostics",
            font=("TkDefaultFont", 13, "bold"),
        ).pack(anchor=tk.W)

        ttk.Label(
            header_frame,
            text="Inspect CUDA runtime, hardware accelerators, VRAM headroom, and storage.",
            font=("TkDefaultFont", 9),
            foreground="gray",
        ).pack(anchor=tk.W, pady=(2, 0))

        # Loading Frame
        self.loading_frame = ttk.Frame(self.main_container)
        self.loading_label = ttk.Label(
            self.loading_frame,
            text="Inspecting hardware, PyTorch runtime & GPU VRAM...",
            font=("TkDefaultFont", 10, "bold"),
        )
        self.loading_label.pack(pady=(40, 10))

        self.loading_progress = ttk.Progressbar(self.loading_frame, mode="indeterminate", length=300)
        self.loading_progress.pack(pady=10)

        self.loading_subtext = ttk.Label(
            self.loading_frame,
            text="Please wait a moment while sensors and CUDA driver initialize.",
            font=("TkDefaultFont", 9),
            foreground="gray",
        )
        self.loading_subtext.pack(pady=(5, 30))

        # Results Frame (holds card sections)
        self.results_frame = ttk.Frame(self.main_container)

        # 1. System & OS Card
        self.card_sys = ttk.LabelFrame(self.results_frame, text=" Host System & Environment ", padding="10")
        self.card_sys.pack(fill=tk.X, pady=4)
        self.card_sys.columnconfigure(1, weight=1)
        self.card_sys.columnconfigure(3, weight=1)

        ttk.Label(self.card_sys, text="Operating System:", font=("TkDefaultFont", 9, "bold")).grid(
            row=0, column=0, sticky=tk.W, padx=4, pady=2
        )
        self.lbl_os = ttk.Label(self.card_sys, text="--")
        self.lbl_os.grid(row=0, column=1, sticky=tk.W, padx=4, pady=2)

        ttk.Label(self.card_sys, text="Python Version:", font=("TkDefaultFont", 9, "bold")).grid(
            row=0, column=2, sticky=tk.W, padx=4, pady=2
        )
        self.lbl_python = ttk.Label(self.card_sys, text="--")
        self.lbl_python.grid(row=0, column=3, sticky=tk.W, padx=4, pady=2)

        ttk.Label(self.card_sys, text="CPU Logical Cores:", font=("TkDefaultFont", 9, "bold")).grid(
            row=1, column=0, sticky=tk.W, padx=4, pady=2
        )
        self.lbl_cpu = ttk.Label(self.card_sys, text="--")
        self.lbl_cpu.grid(row=1, column=1, sticky=tk.W, padx=4, pady=2)

        # 2. PyTorch & AI Frameworks Card
        self.card_ai = ttk.LabelFrame(self.results_frame, text=" PyTorch & Acceleration Runtime ", padding="10")
        self.card_ai.pack(fill=tk.X, pady=4)
        self.card_ai.columnconfigure(1, weight=1)
        self.card_ai.columnconfigure(3, weight=1)

        ttk.Label(self.card_ai, text="PyTorch Build:", font=("TkDefaultFont", 9, "bold")).grid(
            row=0, column=0, sticky=tk.W, padx=4, pady=2
        )
        self.lbl_torch = ttk.Label(self.card_ai, text="--")
        self.lbl_torch.grid(row=0, column=1, sticky=tk.W, padx=4, pady=2)

        ttk.Label(self.card_ai, text="CUDA Acceleration:", font=("TkDefaultFont", 9, "bold")).grid(
            row=0, column=2, sticky=tk.W, padx=4, pady=2
        )
        self.lbl_cuda = ttk.Label(self.card_ai, text="--")
        self.lbl_cuda.grid(row=0, column=3, sticky=tk.W, padx=4, pady=2)

        ttk.Label(self.card_ai, text="Diffusers Library:", font=("TkDefaultFont", 9, "bold")).grid(
            row=1, column=0, sticky=tk.W, padx=4, pady=2
        )
        self.lbl_diffusers = ttk.Label(self.card_ai, text="--")
        self.lbl_diffusers.grid(row=1, column=1, sticky=tk.W, padx=4, pady=2)

        ttk.Label(self.card_ai, text="xFormers Memory:", font=("TkDefaultFont", 9, "bold")).grid(
            row=1, column=2, sticky=tk.W, padx=4, pady=2
        )
        self.lbl_xformers = ttk.Label(self.card_ai, text="--")
        self.lbl_xformers.grid(row=1, column=3, sticky=tk.W, padx=4, pady=2)

        ttk.Label(self.card_ai, text="PyTorch SDPA:", font=("TkDefaultFont", 9, "bold")).grid(
            row=2, column=0, sticky=tk.W, padx=4, pady=2
        )
        self.lbl_sdpa = ttk.Label(self.card_ai, text="--")
        self.lbl_sdpa.grid(row=2, column=1, sticky=tk.W, padx=4, pady=2)

        # 3. GPU Hardware & VRAM Card
        self.card_gpu = ttk.LabelFrame(self.results_frame, text=" GPU Hardware & VRAM Headroom ", padding="10")
        self.card_gpu.pack(fill=tk.X, pady=4)
        self.card_gpu.columnconfigure(1, weight=1)

        ttk.Label(self.card_gpu, text="Device Name:", font=("TkDefaultFont", 9, "bold")).grid(
            row=0, column=0, sticky=tk.W, padx=4, pady=2
        )
        self.lbl_gpu_name = ttk.Label(self.card_gpu, text="--")
        self.lbl_gpu_name.grid(row=0, column=1, sticky=tk.W, padx=4, pady=2)

        ttk.Label(self.card_gpu, text="VRAM Allocation:", font=("TkDefaultFont", 9, "bold")).grid(
            row=1, column=0, sticky=tk.W, padx=4, pady=2
        )
        self.lbl_vram_text = ttk.Label(self.card_gpu, text="--")
        self.lbl_vram_text.grid(row=1, column=1, sticky=tk.W, padx=4, pady=2)

        self.vram_bar = ttk.Progressbar(self.card_gpu, orient=tk.HORIZONTAL, mode="determinate")
        self.vram_bar.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), padx=4, pady=(4, 2))

        gpu_action_frame = ttk.Frame(self.card_gpu)
        gpu_action_frame.grid(row=3, column=0, columnspan=2, sticky=tk.W, padx=4, pady=(4, 0))

        self.btn_free_vram = ttk.Button(
            gpu_action_frame,
            text="🧹 Free Up VRAM Cache",
            command=self.free_vram,
        )
        self.btn_free_vram.pack(side=tk.LEFT, padx=(0, 8))

        self.lbl_vram_feedback = ttk.Label(
            gpu_action_frame,
            text="",
            font=("TkDefaultFont", 9),
        )
        self.lbl_vram_feedback.pack(side=tk.LEFT)

        # 4. Storage Card
        self.card_disk = ttk.LabelFrame(self.results_frame, text=" Target Drive Storage ", padding="10")
        self.card_disk.pack(fill=tk.X, pady=4)
        self.card_disk.columnconfigure(1, weight=1)

        ttk.Label(self.card_disk, text="Target Directory:", font=("TkDefaultFont", 9, "bold")).grid(
            row=0, column=0, sticky=tk.W, padx=4, pady=2
        )
        self.lbl_disk_path = ttk.Label(self.card_disk, text="--", wraplength=420)
        self.lbl_disk_path.grid(row=0, column=1, sticky=tk.W, padx=4, pady=2)

        ttk.Label(self.card_disk, text="Capacity:", font=("TkDefaultFont", 9, "bold")).grid(
            row=1, column=0, sticky=tk.W, padx=4, pady=2
        )
        self.lbl_disk_text = ttk.Label(self.card_disk, text="--")
        self.lbl_disk_text.grid(row=1, column=1, sticky=tk.W, padx=4, pady=2)

        self.disk_bar = ttk.Progressbar(self.card_disk, orient=tk.HORIZONTAL, mode="determinate")
        self.disk_bar.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), padx=4, pady=(4, 2))

        # 5. Recommendation / Assessment Banner
        self.card_rec = ttk.Frame(self.results_frame, padding="8")
        self.card_rec.pack(fill=tk.X, pady=6)
        self.lbl_rec = ttk.Label(
            self.card_rec,
            text="",
            wraplength=550,
            font=("TkDefaultFont", 9, "italic"),
        )
        self.lbl_rec.pack(anchor=tk.W)

        # Bottom Action Bar
        bottom_bar = ttk.Frame(self.main_container)
        bottom_bar.pack(fill=tk.X, pady=(10, 0), side=tk.BOTTOM)

        self.btn_refresh = ttk.Button(bottom_bar, text="⟳ Re-scan", command=self.start_scan)
        self.btn_refresh.pack(side=tk.LEFT, padx=4)

        self.btn_copy = ttk.Button(bottom_bar, text="📋 Copy Report", command=self.copy_report)
        self.btn_copy.pack(side=tk.LEFT, padx=4)

        self.copy_feedback = ttk.Label(bottom_bar, text="", foreground="green", font=("TkDefaultFont", 9))
        self.copy_feedback.pack(side=tk.LEFT, padx=8)

        self.btn_close = ttk.Button(bottom_bar, text="Close", command=self.destroy)
        self.btn_close.pack(side=tk.RIGHT, padx=4)

    def start_scan(self):
        if self._is_loading:
            return

        self._is_loading = True
        self.btn_refresh.config(state="disabled")
        self.btn_copy.config(state="disabled")
        self.copy_feedback.config(text="")

        self.results_frame.pack_forget()
        self.loading_frame.pack(fill=tk.BOTH, expand=True)
        self.loading_progress.start(10)

        # Worker thread
        thread = threading.Thread(target=self._run_diagnostics_worker, daemon=True)
        thread.start()

    def _run_diagnostics_worker(self):
        try:
            diag = get_system_diagnostics(self.target_path)
        except Exception as e:
            diag = {"error": str(e)}

        if self.winfo_exists():
            self.after(0, self._render_results, diag)

    def _render_results(self, diag: Dict[str, Any]):
        self._is_loading = False
        self._diagnostics_data = diag
        self.loading_progress.stop()
        self.loading_frame.pack_forget()
        self.results_frame.pack(fill=tk.BOTH, expand=True)

        self.btn_refresh.config(state="normal")
        self.btn_copy.config(state="normal")

        # System
        self.lbl_os.config(text=str(diag.get("os", "Unknown")))
        self.lbl_python.config(text=str(diag.get("python", "Unknown")))
        self.lbl_cpu.config(text=f"{diag.get('cpu_count', 1)} cores")

        # PyTorch
        self.lbl_torch.config(text=str(diag.get("torch_version", "Not installed")))
        if diag.get("cuda_available"):
            cuda_ver = diag.get("cuda_version", "N/A")
            self.lbl_cuda.config(text=f"✓ Enabled (CUDA {cuda_ver})", foreground="green")
        else:
            self.lbl_cuda.config(text="✕ Not Available (CPU mode)", foreground="red")

        self.lbl_diffusers.config(text=str(diag.get("diffusers_version", "Not installed")))
        if diag.get("xformers_available"):
            self.lbl_xformers.config(text="✓ Available", foreground="green")
        else:
            self.lbl_xformers.config(text="✕ Not installed", foreground="gray")

        if diag.get("sdpa_available"):
            self.lbl_sdpa.config(text="✓ Available (Native)", foreground="green")
        else:
            self.lbl_sdpa.config(text="✕ Not available", foreground="gray")

        # GPU
        self.lbl_gpu_name.config(text=str(diag.get("gpu_name", "None")))
        if diag.get("cuda_available"):
            self.btn_free_vram.config(state="normal")
            tot_vram = diag.get("gpu_vram_total_gb", 0.0)
            free_vram = diag.get("gpu_vram_free_gb", 0.0)
            used_vram = diag.get("gpu_vram_used_gb", 0.0)
            pct_vram = diag.get("gpu_vram_percent", 0.0)

            self.lbl_vram_text.config(
                text=f"{free_vram:.2f} GB free  |  {used_vram:.2f} GB used  /  {tot_vram:.2f} GB total ({pct_vram}% used)"
            )
            self.vram_bar["value"] = pct_vram
        else:
            self.btn_free_vram.config(state="disabled")
            self.lbl_vram_text.config(text="No NVIDIA GPU with CUDA active.")
            self.vram_bar["value"] = 0

        # Storage
        tgt = str(diag.get("target_path", "."))
        if len(tgt) > 60:
            tgt = "..." + tgt[-57:]
        self.lbl_disk_path.config(text=tgt)

        tot_disk = diag.get("disk_total_gb", 0.0)
        free_disk = diag.get("disk_free_gb", 0.0)
        used_disk = diag.get("disk_used_gb", 0.0)
        pct_disk = diag.get("disk_percent", 0.0)
        self.lbl_disk_text.config(
            text=f"{free_disk:.2f} GB free  |  {used_disk:.2f} GB used  /  {tot_disk:.2f} GB total ({pct_disk}% used)"
        )
        self.disk_bar["value"] = pct_disk

        # Recommendation
        rec = str(diag.get("recommendation", ""))
        if diag.get("cuda_available"):
            color = "#006622" if diag.get("gpu_vram_total_gb", 0) >= 12 else "#b35900"
        else:
            color = "#cc0000"
        self.lbl_rec.config(text=f"💡 Assessment: {rec}", foreground=color)

    def free_vram(self):
        self.btn_free_vram.config(state="disabled")
        self.lbl_vram_feedback.config(text="Emptying VRAM cache...", foreground="#b35900")

        def worker():
            from src.logic.system_info import free_vram_cache, get_system_diagnostics
            res = free_vram_cache()
            diag = get_system_diagnostics(self.target_path)

            def update_ui():
                if not self.winfo_exists():
                    return
                self._render_results(diag)
                msg = res.get("message", "VRAM cache emptied.")
                color = "#006622" if res.get("freed_gb", 0) > 0 else "#555555"
                self.lbl_vram_feedback.config(text=f"✓ {msg}", foreground=color)
                self.after(4000, lambda: self.lbl_vram_feedback.config(text="") if self.winfo_exists() else None)

            self.after(0, update_ui)

        threading.Thread(target=worker, daemon=True).start()

    def copy_report(self):
        if not self._diagnostics_data:
            return
        report = format_diagnostics_report(self._diagnostics_data)
        self.clipboard_clear()
        self.clipboard_append(report)
        self.copy_feedback.config(text="✓ Copied report to clipboard!")
        self.after(2500, lambda: self.copy_feedback.config(text=""))

    def _on_close(self):
        global _active_dialog
        _active_dialog = None
        self.destroy()


def show_system_diagnostics_dialog(parent: tk.Misc, target_path: str = ".") -> SystemDiagnosticsDialog:
    """
    Open or bring to front the SystemDiagnosticsDialog.
    """
    global _active_dialog
    if _active_dialog is not None and _active_dialog.winfo_exists():
        _active_dialog.lift()
        _active_dialog.focus_force()
        return _active_dialog

    dialog = SystemDiagnosticsDialog(parent, target_path=target_path)
    _active_dialog = dialog
    return dialog
