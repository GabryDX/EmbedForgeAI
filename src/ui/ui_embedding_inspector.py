from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, Optional

from src.logic.embedding_inspector import format_embedding_report, inspect_embedding_file

_active_dialog: Optional[EmbeddingInspectorDialog] = None


class EmbeddingInspectorDialog(tk.Toplevel):
    def __init__(self, parent: tk.Misc, initial_file: Optional[str] = None):
        super().__init__(parent)
        self.title("Embedding Inspector & Health Validator")
        self.geometry("1200x620")
        self.minsize(620, 500)
        self.resizable(True, True)

        self._info: Dict[str, Any] = {}
        self._setup_ui()

        if initial_file:
            self.load_file(initial_file)

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _setup_ui(self):
        container = ttk.Frame(self, padding="15")
        container.pack(fill=tk.BOTH, expand=True)

        # Header Frame
        header = ttk.Frame(container)
        header.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(
            header,
            text="Embedding Inspector & Validator",
            font=("TkDefaultFont", 13, "bold"),
        ).pack(anchor=tk.W)

        ttk.Label(
            header,
            text="Inspect .safetensors / .pt embeddings, verify tensor health, detect model family, and get WebUI prompt syntax.",
            font=("TkDefaultFont", 9),
            foreground="gray",
        ).pack(anchor=tk.W, pady=(2, 0))

        # File selection row
        file_frame = ttk.Frame(container)
        file_frame.pack(fill=tk.X, pady=(0, 10))

        self.file_path_var = tk.StringVar(value="")
        self.file_entry = ttk.Entry(file_frame, textvariable=self.file_path_var)
        self.file_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))

        ttk.Button(file_frame, text="Browse Embedding...", command=self.browse_file).pack(side=tk.LEFT)

        # Results Notebook / Card Container
        self.card_frame = ttk.LabelFrame(container, text=" Inspection Summary ", padding="12")
        self.card_frame.pack(fill=tk.BOTH, expand=True, pady=4)
        self.card_frame.columnconfigure(1, weight=1)
        self.card_frame.columnconfigure(3, weight=1)

        # Row 0: Architecture & Token
        ttk.Label(self.card_frame, text="Architecture:", font=("TkDefaultFont", 9, "bold")).grid(
            row=0, column=0, sticky=tk.W, padx=4, pady=3
        )
        self.lbl_arch = ttk.Label(self.card_frame, text="--")
        self.lbl_arch.grid(row=0, column=1, sticky=tk.W, padx=4, pady=3)

        ttk.Label(self.card_frame, text="Placeholder Token:", font=("TkDefaultFont", 9, "bold")).grid(
            row=0, column=2, sticky=tk.W, padx=4, pady=3
        )
        self.lbl_token = ttk.Label(self.card_frame, text="--", font=("TkDefaultFont", 10, "bold"), foreground="#0066cc")
        self.lbl_token.grid(row=0, column=3, sticky=tk.W, padx=4, pady=3)

        # Row 1: File size & format
        ttk.Label(self.card_frame, text="Format & Size:", font=("TkDefaultFont", 9, "bold")).grid(
            row=1, column=0, sticky=tk.W, padx=4, pady=3
        )
        self.lbl_size = ttk.Label(self.card_frame, text="--")
        self.lbl_size.grid(row=1, column=1, sticky=tk.W, padx=4, pady=3)

        ttk.Label(self.card_frame, text="Average L2 Norm:", font=("TkDefaultFont", 9, "bold")).grid(
            row=1, column=2, sticky=tk.W, padx=4, pady=3
        )
        self.lbl_norm = ttk.Label(self.card_frame, text="--")
        self.lbl_norm.grid(row=1, column=3, sticky=tk.W, padx=4, pady=3)

        # Row 2: Health Status Indicator
        ttk.Label(self.card_frame, text="Health Status:", font=("TkDefaultFont", 9, "bold")).grid(
            row=2, column=0, sticky=tk.W, padx=4, pady=3
        )
        self.lbl_health = ttk.Label(self.card_frame, text="Please select a file.", font=("TkDefaultFont", 9, "bold"))
        self.lbl_health.grid(row=2, column=1, columnspan=3, sticky=tk.W, padx=4, pady=3)

        # Tensors Detail Box
        ttk.Label(self.card_frame, text="Tensor Breakdown:", font=("TkDefaultFont", 9, "bold")).grid(
            row=3, column=0, sticky=tk.NW, padx=4, pady=(8, 2)
        )
        self.tensor_text = tk.Text(self.card_frame, height=5, font=("Consolas", 9), wrap=tk.NONE)
        self.tensor_text.grid(row=4, column=0, columnspan=4, sticky=(tk.W, tk.E, tk.N, tk.S), padx=4, pady=(0, 6))

        # Syntax Helpers
        syntax_frame = ttk.LabelFrame(container, text=" Quick Usage Syntax ", padding="10")
        syntax_frame.pack(fill=tk.X, pady=6)
        syntax_frame.columnconfigure(1, weight=1)

        ttk.Label(syntax_frame, text="WebUI / Forge:", font=("TkDefaultFont", 9, "bold")).grid(
            row=0, column=0, sticky=tk.W, padx=4, pady=2
        )
        self.lbl_webui = ttk.Label(syntax_frame, text="--", foreground="#333333")
        self.lbl_webui.grid(row=0, column=1, sticky=tk.W, padx=4, pady=2)

        ttk.Label(syntax_frame, text="ComfyUI:", font=("TkDefaultFont", 9, "bold")).grid(
            row=1, column=0, sticky=tk.W, padx=4, pady=2
        )
        self.lbl_comfy = ttk.Label(syntax_frame, text="--", foreground="#333333")
        self.lbl_comfy.grid(row=1, column=1, sticky=tk.W, padx=4, pady=2)

        # Action Buttons
        btn_bar = ttk.Frame(container)
        btn_bar.pack(fill=tk.X, pady=(10, 0))

        self.btn_copy_report = ttk.Button(btn_bar, text="📋 Copy Full Report", command=self.copy_report, state="disabled")
        self.btn_copy_report.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_copy_prompt = ttk.Button(btn_bar, text="💬 Copy Prompt Token", command=self.copy_token, state="disabled")
        self.btn_copy_prompt.pack(side=tk.LEFT, padx=6)

        self.btn_test_embedding = ttk.Button(
            btn_bar,
            text="🎨 Test in Preview",
            command=self.test_embedding,
            state="disabled",
        )
        self.btn_test_embedding.pack(side=tk.LEFT, padx=6)

        self.lbl_feedback = ttk.Label(btn_bar, text="", font=("TkDefaultFont", 9), foreground="#006622")
        self.lbl_feedback.pack(side=tk.LEFT, padx=10)

        ttk.Button(btn_bar, text="Close", command=self._on_close).pack(side=tk.RIGHT)

    def browse_file(self):
        f = filedialog.askopenfilename(
            title="Select Textual Inversion Embedding",
            filetypes=[("Embedding Files", "*.safetensors *.pt"), ("Safetensors", "*.safetensors"), ("PyTorch", "*.pt"), ("All Files", "*.*")],
        )
        if f:
            self.load_file(f)

    def load_file(self, file_path: str):
        self.file_path_var.set(file_path)
        info = inspect_embedding_file(file_path)
        self._info = info

        if not info["exists"]:
            self.btn_test_embedding.config(state="disabled")
            messagebox.showerror("File Error", info.get("error", "File could not be found."))
            return

        if not info["is_valid"]:
            self.btn_test_embedding.config(state="disabled")
            messagebox.showwarning("Parse Warning", info.get("error", "Could not parse embedding."))
            return

        self.lbl_arch.config(text=info["model_family"])
        self.lbl_token.config(text=info["placeholder_token"])
        self.lbl_size.config(text=f"{info['format']} ({info['file_size_kb']} KB)")
        self.lbl_norm.config(text=str(info["l2_norm"]))

        self.lbl_health.config(
            text=info["status"],
            foreground=info["status_color"],
        )

        self.tensor_text.config(state="normal")
        self.tensor_text.delete("1.0", tk.END)
        for name, stats in info["tensors"].items():
            shape_str = "x".join(map(str, stats["shape"]))
            self.tensor_text.insert(
                tk.END,
                f"• {name:15}: Shape [{shape_str}] | Type: {stats['dtype']} | Norm: {stats['norm']} | Mean: {stats['mean']}\n"
            )
        self.tensor_text.config(state="disabled")

        self.lbl_webui.config(text=info["webui_syntax"])
        self.lbl_comfy.config(text=info["comfyui_syntax"])

        self.btn_copy_report.config(state="normal")
        self.btn_copy_prompt.config(state="normal")
        self.btn_test_embedding.config(state="normal")

    def test_embedding(self):
        f = self.file_path_var.get().strip()
        if not f or not Path(f).exists():
            return
        from src.ui.ui_inference_tester import EmbeddingInferenceTesterWindow

        EmbeddingInferenceTesterWindow(self.dialog, initial_embedding_path=f)

    def copy_report(self):
        if not self._info:
            return
        report = format_embedding_report(self._info)
        self.clipboard_clear()
        self.clipboard_append(report)
        self.lbl_feedback.config(text="✓ Copied report to clipboard!")
        self.after(2500, lambda: self.lbl_feedback.config(text="") if self.winfo_exists() else None)

    def copy_token(self):
        token = self._info.get("placeholder_token", "")
        if token:
            self.clipboard_clear()
            self.clipboard_append(token)
            self.lbl_feedback.config(text=f"✓ Copied '{token}' to clipboard!")
            self.after(2500, lambda: self.lbl_feedback.config(text="") if self.winfo_exists() else None)

    def _on_close(self):
        global _active_dialog
        _active_dialog = None
        self.destroy()


def show_embedding_inspector_dialog(parent: tk.Misc, initial_file: Optional[str] = None) -> EmbeddingInspectorDialog:
    global _active_dialog
    if _active_dialog is not None and _active_dialog.winfo_exists():
        if initial_file:
            _active_dialog.load_file(initial_file)
        _active_dialog.lift()
        _active_dialog.focus_force()
        return _active_dialog

    dialog = EmbeddingInspectorDialog(parent, initial_file=initial_file)
    _active_dialog = dialog
    return dialog
