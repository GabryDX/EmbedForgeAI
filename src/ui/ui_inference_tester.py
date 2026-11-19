from __future__ import annotations

import random
import threading
from pathlib import Path
from typing import Any, Optional

from PIL import Image

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import ImageTk

    TK_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    tk = None  # type: ignore
    filedialog = None  # type: ignore
    messagebox = None  # type: ignore
    ttk = None  # type: ignore
    ImageTk = None  # type: ignore
    TK_AVAILABLE = False


if TK_AVAILABLE:

    class EmbeddingInferenceTesterWindow(tk.Toplevel):
        """
        Standalone Quick Inference Preview Window to verify learned embeddings.
        Runs generation asynchronously in a background thread to prevent UI freezing.
        """

        def __init__(
            self,
            parent: Any,
            initial_embedding_path: Optional[str] = None,
            initial_model: Optional[str] = None,
            initial_prompt: Optional[str] = None,
            model_family: str = "sd15",
        ):
            super().__init__(parent)
            self.title("EmbedForgeAI — Quick Inference Preview")
            self.geometry("1020x720")
            self.minsize(850, 600)

            self.model_family_var = tk.StringVar(value=model_family)
            default_model = (
                "stabilityai/stable-diffusion-xl-base-1.0"
                if model_family == "sdxl"
                else "runwayml/stable-diffusion-v1-5"
            )
            self.model_path_var = tk.StringVar(value=initial_model or default_model)
            self.embedding_path_var = tk.StringVar(value=initial_embedding_path or "")
            self.prompt_var = tk.StringVar(
                value=initial_prompt or "a portrait photo of <token>, 8k high quality"
            )
            self.neg_prompt_var = tk.StringVar(
                value="blurry, distorted, bad quality, lowres"
            )
            self.steps_var = tk.IntVar(value=20)
            self.cfg_var = tk.DoubleVar(value=7.5)
            self.seed_var = tk.StringVar(value="42")
            self.resolution_var = tk.IntVar(value=1024 if model_family == "sdxl" else 512)

            self.status_var = tk.StringVar(value="Ready. Configure parameters and click Generate.")
            self.is_generating = False
            self.last_generated_image: Optional[Image.Image] = None
            self._preview_photo: Optional[ImageTk.PhotoImage] = None

            self._create_widgets()

            # If embedding given, auto-insert placeholder into prompt if missing
            if initial_embedding_path:
                self._detect_placeholder_for_prompt(initial_embedding_path)

        def _detect_placeholder_for_prompt(self, emb_path: str):
            try:
                from src.logic.embedding_inspector import inspect_embedding_file

                info = inspect_embedding_file(emb_path)
                if info.get("is_valid") and info.get("placeholder_token") != "Unknown":
                    token = info["placeholder_token"]
                    cur_prompt = self.prompt_var.get()
                    if "<token>" in cur_prompt:
                        self.prompt_var.set(cur_prompt.replace("<token>", token))
                    if info.get("model_family") == "SDXL 1.0":
                        self.model_family_var.set("sdxl")
                        self.resolution_var.set(1024)
                        if "v1-5" in self.model_path_var.get():
                            self.model_path_var.set(
                                "stabilityai/stable-diffusion-xl-base-1.0"
                            )
            except Exception:
                pass

        def _create_widgets(self):
            paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
            paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

            # Left Panel: Controls & Settings
            left_frame = ttk.Frame(paned, padding="10")
            paned.add(left_frame, weight=1)

            # Model Settings Frame
            model_frame = ttk.LabelFrame(left_frame, text="Model & Embedding", padding="10")
            model_frame.pack(fill=tk.X, pady=(0, 10))

            ttk.Label(model_frame, text="Model Family:").grid(row=0, column=0, sticky=tk.W, pady=2)
            family_combo = ttk.Combobox(
                model_frame,
                textvariable=self.model_family_var,
                values=["sd15", "sdxl"],
                state="readonly",
                width=10,
            )
            family_combo.grid(row=0, column=1, sticky=tk.W, pady=2)
            family_combo.bind("<<ComboboxSelected>>", self._on_family_changed)

            ttk.Label(model_frame, text="Base Model:").grid(row=1, column=0, sticky=tk.W, pady=2)
            model_ent = ttk.Entry(model_frame, textvariable=self.model_path_var, width=32)
            model_ent.grid(row=1, column=1, sticky=(tk.W, tk.E), pady=2)
            ttk.Button(model_frame, text="Browse...", width=8, command=self._browse_model).grid(
                row=1, column=2, padx=4
            )

            ttk.Label(model_frame, text="Embedding File:").grid(row=2, column=0, sticky=tk.W, pady=2)
            emb_ent = ttk.Entry(model_frame, textvariable=self.embedding_path_var, width=32)
            emb_ent.grid(row=2, column=1, sticky=(tk.W, tk.E), pady=2)
            ttk.Button(model_frame, text="Browse...", width=8, command=self._browse_embedding).grid(
                row=2, column=2, padx=4
            )

            # Prompt Frame
            prompt_frame = ttk.LabelFrame(left_frame, text="Prompts", padding="10")
            prompt_frame.pack(fill=tk.X, pady=(0, 10))

            ttk.Label(prompt_frame, text="Positive Prompt:").pack(anchor=tk.W)
            self.prompt_entry = ttk.Entry(prompt_frame, textvariable=self.prompt_var)
            self.prompt_entry.pack(fill=tk.X, pady=(2, 6))

            ttk.Label(prompt_frame, text="Negative Prompt:").pack(anchor=tk.W)
            self.neg_entry = ttk.Entry(prompt_frame, textvariable=self.neg_prompt_var)
            self.neg_entry.pack(fill=tk.X, pady=(2, 2))

            # Generation Parameters Frame
            params_frame = ttk.LabelFrame(left_frame, text="Inference Parameters", padding="10")
            params_frame.pack(fill=tk.X, pady=(0, 10))

            ttk.Label(params_frame, text="Steps:").grid(row=0, column=0, sticky=tk.W, pady=2)
            ttk.Spinbox(params_frame, from_=5, to=100, textvariable=self.steps_var, width=8).grid(
                row=0, column=1, sticky=tk.W, pady=2
            )

            ttk.Label(params_frame, text="CFG Scale:").grid(row=0, column=2, sticky=tk.W, pady=2, padx=(10, 0))
            ttk.Spinbox(
                params_frame,
                from_=1.0,
                to=20.0,
                increment=0.5,
                textvariable=self.cfg_var,
                width=8,
            ).grid(row=0, column=3, sticky=tk.W, pady=2)

            ttk.Label(params_frame, text="Seed (-1=rnd):").grid(row=1, column=0, sticky=tk.W, pady=2)
            ttk.Entry(params_frame, textvariable=self.seed_var, width=8).grid(
                row=1, column=1, sticky=tk.W, pady=2
            )

            ttk.Label(params_frame, text="Resolution:").grid(row=1, column=2, sticky=tk.W, pady=2, padx=(10, 0))
            res_combo = ttk.Combobox(
                params_frame,
                textvariable=self.resolution_var,
                values=[512, 768, 1024],
                state="readonly",
                width=8,
            )
            res_combo.grid(row=1, column=3, sticky=tk.W, pady=2)

            # Action Frame
            action_frame = ttk.Frame(left_frame)
            action_frame.pack(fill=tk.X, pady=10)

            self.gen_btn = ttk.Button(
                action_frame,
                text="🎨 Generate Test Image",
                command=self._start_generation,
            )
            self.gen_btn.pack(fill=tk.X, ipady=4)

            self.prog_bar = ttk.Progressbar(left_frame, mode="indeterminate")
            self.prog_bar.pack(fill=tk.X, pady=5)

            status_lbl = ttk.Label(
                left_frame, textvariable=self.status_var, wraplength=380, foreground="blue"
            )
            status_lbl.pack(fill=tk.X, pady=5)

            # Right Panel: Preview & Actions
            right_frame = ttk.LabelFrame(paned, text="Output Preview", padding="10")
            paned.add(right_frame, weight=1)

            self.preview_lbl = ttk.Label(right_frame, text="No image generated yet", anchor=tk.CENTER)
            self.preview_lbl.pack(fill=tk.BOTH, expand=True)

            bottom_bar = ttk.Frame(right_frame)
            bottom_bar.pack(fill=tk.X, pady=(5, 0))

            self.save_btn = ttk.Button(
                bottom_bar,
                text="💾 Save Image...",
                state=tk.DISABLED,
                command=self._save_image,
            )
            self.save_btn.pack(side=tk.LEFT, padx=4)

            ttk.Button(bottom_bar, text="Close", command=self.destroy).pack(side=tk.RIGHT, padx=4)

        def _on_family_changed(self, *_args):
            family = self.model_family_var.get()
            if family == "sdxl":
                if "v1-5" in self.model_path_var.get():
                    self.model_path_var.set("stabilityai/stable-diffusion-xl-base-1.0")
                self.resolution_var.set(1024)
            else:
                if "xl" in self.model_path_var.get():
                    self.model_path_var.set("runwayml/stable-diffusion-v1-5")
                self.resolution_var.set(512)

        def _browse_model(self):
            path = filedialog.askdirectory(title="Select Model Directory")
            if path:
                self.model_path_var.set(path)

        def _browse_embedding(self):
            path = filedialog.askopenfilename(
                title="Select Embedding File",
                filetypes=[("Embedding Checkpoints", "*.safetensors *.pt"), ("All Files", "*.*")],
            )
            if path:
                self.embedding_path_var.set(path)
                self._detect_placeholder_for_prompt(path)

        def _start_generation(self):
            if self.is_generating:
                return

            model_path = self.model_path_var.get().strip()
            prompt = self.prompt_var.get().strip()
            if not model_path:
                messagebox.showerror("Missing Model", "Please specify a base model.")
                return
            if not prompt:
                messagebox.showerror("Missing Prompt", "Please specify a prompt.")
                return

            emb_path = self.embedding_path_var.get().strip() or None
            neg_prompt = self.neg_prompt_var.get().strip()
            steps = self.steps_var.get()
            cfg = self.cfg_var.get()

            seed_str = self.seed_var.get().strip()
            seed = int(seed_str) if seed_str.lstrip("-").isdigit() and int(seed_str) >= 0 else random.randint(1, 99999999)
            res = self.resolution_var.get()
            family = self.model_family_var.get()

            self.is_generating = True
            self.gen_btn.config(state=tk.DISABLED)
            self.save_btn.config(state=tk.DISABLED)
            self.prog_bar.start(10)
            self.status_var.set("Loading pipeline and generating image...")

            def worker():
                try:
                    from src.logic.inference_runner import run_test_inference

                    def on_progress(msg: str):
                        self.after(0, lambda m=msg: self.status_var.set(m))

                    img = run_test_inference(
                        model_id_or_path=model_path,
                        prompt=prompt,
                        embedding_path=emb_path,
                        negative_prompt=neg_prompt,
                        steps=steps,
                        guidance_scale=cfg,
                        seed=seed,
                        width=res,
                        height=res,
                        model_family=family,
                        progress_callback=on_progress,
                    )
                    self.after(0, lambda: self._on_generation_success(img, seed))
                except Exception as e:
                    self.after(0, lambda err=e: self._on_generation_error(err))

            thread = threading.Thread(target=worker, daemon=True)
            thread.start()

        def _on_generation_success(self, image: Image.Image, seed: int):
            self.is_generating = False
            self.last_generated_image = image
            self.prog_bar.stop()
            self.gen_btn.config(state=tk.NORMAL)
            self.save_btn.config(state=tk.NORMAL)
            self.status_var.set(f"Completed! Seed: {seed}")

            # Display resized preview in label
            try:
                preview = image.copy()
                preview.thumbnail((460, 460), Image.Resampling.LANCZOS)
                self._preview_photo = ImageTk.PhotoImage(preview)
                self.preview_lbl.config(image=self._preview_photo, text="")
            except Exception as e:
                self.preview_lbl.config(text=f"Display error: {e}")

        def _on_generation_error(self, error: Exception):
            self.is_generating = False
            self.prog_bar.stop()
            self.gen_btn.config(state=tk.NORMAL)
            self.status_var.set(f"Error: {error}")
            messagebox.showerror("Inference Error", f"Image generation failed:\n\n{error}")

        def _save_image(self):
            if not self.last_generated_image:
                return
            path = filedialog.asksaveasfilename(
                title="Save Generated Image",
                defaultextension=".png",
                filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg")],
            )
            if path:
                try:
                    self.last_generated_image.save(path)
                    self.status_var.set(f"Saved image to {Path(path).name}!")
                except Exception as e:
                    messagebox.showerror("Save Error", f"Could not save image: {e}")
