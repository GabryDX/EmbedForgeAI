import os
import threading
import tkinter as tk
from tkinter import ttk


def open_child_window(import_path, class_name):
    module = __import__(import_path, fromlist=[class_name])
    cls = getattr(module, class_name)
    win = tk.Toplevel()
    cls(win)


def open_data_preparation_window():
    open_child_window("src.ui.ui_data_preparation", "TextualInversionDataPreparationUI")


def open_train_textual_inversion_window():
    open_child_window("src.ui.textual_inversion", "TextualInversionTrainingUI")


class TextualInversionUI:
    def __init__(self, root):
        self.root = root
        self.root.title("EmbedForgeAI — Textual Inversion Studio")
        self.root.geometry("600x520")
        self.root.minsize(540, 480)
        self.root.resizable(True, True)

        self.setup_ui()
        self.center_window()
        self._load_hardware_badge_async()

    def center_window(self):
        self.root.update_idletasks()
        width = 650
        height = 650
        x = max(0, (self.root.winfo_screenwidth() // 2) - (width // 2))
        y = max(0, (self.root.winfo_screenheight() // 2) - (height // 2))
        self.root.geometry(f"{width}x{height}+{x}+{y}")

    def setup_ui(self):
        self.main_frame = ttk.Frame(self.root, padding="15")
        self.main_frame.pack(fill=tk.BOTH, expand=True)

        # Header Title & Subtitle
        header_frame = ttk.Frame(self.main_frame)
        header_frame.pack(fill=tk.X, pady=(0, 12))

        ttk.Label(
            header_frame,
            text="EmbedForgeAI",
            font=("TkDefaultFont", 16, "bold"),
        ).pack(anchor=tk.W)

        ttk.Label(
            header_frame,
            text="Modular Dataset Preparation & Textual Inversion Studio (SD 1.5 & SDXL)",
            font=("TkDefaultFont", 9),
            foreground="gray",
        ).pack(anchor=tk.W, pady=(2, 0))

        ttk.Separator(self.main_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=(0, 12))

        # Card 1: Data Preparation
        card1 = ttk.LabelFrame(self.main_frame, text=" 🖼️ Module 1: Dataset Preparation ", padding="12")
        card1.pack(fill=tk.X, pady=6)
        card1.columnconfigure(0, weight=1)

        desc1 = (
            "Standalone preprocessing pipeline: square padding, YOLO/Haar body & face detection, "
            "standardized resolution normalization (512-1024px), and automated BLIP captioning."
        )
        ttk.Label(card1, text=desc1, wraplength=520, justify=tk.LEFT).grid(
            row=0, column=0, sticky=tk.W, pady=(0, 8)
        )

        btn1_frame = ttk.Frame(card1)
        btn1_frame.grid(row=1, column=0, sticky=tk.W)
        ttk.Button(
            btn1_frame,
            text="Launch Data Preparation UI",
            command=open_data_preparation_window,
        ).pack(side=tk.LEFT)

        # Card 2: Training Studio
        card2 = ttk.LabelFrame(self.main_frame, text=" 🧠 Module 2: Textual Inversion Trainer ", padding="12")
        card2.pack(fill=tk.X, pady=6)
        card2.columnconfigure(0, weight=1)

        desc2 = (
            "Standalone embedding trainer for Stable Diffusion 1.5 & SDXL 1.0. "
            "Features 1-click profiles, gradient masking, mixed precision, and live loss charts."
        )
        ttk.Label(card2, text=desc2, wraplength=520, justify=tk.LEFT).grid(
            row=0, column=0, sticky=tk.W, pady=(0, 8)
        )

        btn2_frame = ttk.Frame(card2)
        btn2_frame.grid(row=1, column=0, sticky=tk.W)
        ttk.Button(
            btn2_frame,
            text="Launch Training Studio UI",
            command=open_train_textual_inversion_window,
        ).pack(side=tk.LEFT)

        # Quick Utilities Row
        tools_frame = ttk.Frame(self.main_frame)
        tools_frame.pack(fill=tk.X, pady=(10, 0))

        ttk.Button(
            tools_frame,
            text="⚡ System Diagnostics",
            command=self.show_system_diagnostics,
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            tools_frame,
            text="🔍 Inspect Embedding",
            command=self.show_embedding_inspector,
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            tools_frame,
            text="🎨 Test Embedding",
            command=self.show_inference_tester,
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            tools_frame,
            text="📖 Documentation",
            command=self.show_docs,
        ).pack(side=tk.LEFT)

        # Hardware & Version Status Footer
        footer_frame = ttk.Frame(self.main_frame)
        footer_frame.pack(fill=tk.X, side=tk.BOTTOM, pady=(12, 0))

        ttk.Separator(footer_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=(0, 6))

        self.hardware_status_lbl = ttk.Label(
            footer_frame,
            text="Checking hardware acceleration...",
            font=("TkDefaultFont", 8),
            foreground="gray",
        )
        self.hardware_status_lbl.pack(side=tk.LEFT)

        ttk.Label(
            footer_frame,
            text="v0.1.0",
            font=("TkDefaultFont", 8),
            foreground="gray",
        ).pack(side=tk.RIGHT)

    def show_system_diagnostics(self):
        from src.ui.ui_diagnostics import show_system_diagnostics_dialog
        show_system_diagnostics_dialog(self.root, target_path=".")

    def show_embedding_inspector(self):
        from src.ui.ui_embedding_inspector import show_embedding_inspector_dialog
        show_embedding_inspector_dialog(self.root)

    def show_inference_tester(self):
        from src.ui.ui_inference_tester import EmbeddingInferenceTesterWindow
        EmbeddingInferenceTesterWindow(self.root)

    def show_docs(self):
        from src.logic.system_info import open_folder_in_file_manager
        docs_dir = os.path.join(os.path.dirname(__file__), "..", "..", "docs")
        open_folder_in_file_manager(docs_dir)

    def _load_hardware_badge_async(self):
        def worker():
            from src.logic.system_info import get_system_diagnostics
            diag = get_system_diagnostics(".")

            def update_ui():
                if not self.root.winfo_exists():
                    return
                if diag.get("cuda_available"):
                    gpu = diag.get("gpu_name", "NVIDIA GPU")
                    vram = diag.get("gpu_vram_total_gb", 0)
                    self.hardware_status_lbl.config(
                        text=f"🟢 CUDA Ready: {gpu} ({vram:.1f} GB VRAM)",
                        foreground="#006622",
                    )
                else:
                    self.hardware_status_lbl.config(
                        text="⚠️ CPU Mode (No CUDA acceleration detected)",
                        foreground="#885500",
                    )

            self.root.after(0, update_ui)

        threading.Thread(target=worker, daemon=True).start()


def main():
    from src.logic.system_info import load_dotenv_if_present
    load_dotenv_if_present()
    root = tk.Tk()
    _ = TextualInversionUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
