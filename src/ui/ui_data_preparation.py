from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from src.logic.data_preparation import DataPreparationPipeline


class TextualInversionDataPreparationUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Stable Diffusion Textual Inversion Data Preparation")
        self.root.resizable(True, True)

        self.dataset_folder: str | None = None
        self.output_folder: str | None = None

        self.setup_ui()

    def setup_ui(self):
        self.main_frame = ttk.Frame(self.root, padding="10")
        self.main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        self.main_frame.columnconfigure(0, weight=1)

        ttk.Label(
            self.main_frame,
            text="Textual Inversion Data Preparation",
            font=("Arial", 14, "bold"),
        ).grid(row=0, column=0, columnspan=2, pady=10)

        self._setup_step1()
        self._setup_step2()
        self._setup_step3()
        self._setup_step4()
        self._setup_step5()
        self._setup_bottom_controls()

    def _setup_step1(self):
        setup_frame = ttk.LabelFrame(self.main_frame, text="Step 1: Setup", padding="10")
        setup_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        setup_frame.columnconfigure(0, weight=1)

        self.dataset_folder_var = tk.StringVar()
        self.output_folder_var = tk.StringVar()

        self.dataset_folder_entry = ttk.Entry(setup_frame, textvariable=self.dataset_folder_var, width=60)
        self.dataset_folder_entry.grid(row=0, column=0, sticky=(tk.W, tk.E), padx=(0, 10), pady=3)

        ttk.Button(setup_frame, text="Select Dataset Folder", command=self.select_dataset_folder).grid(
            row=0, column=1, padx=(0, 5), pady=3
        )

        self.output_folder_entry = ttk.Entry(setup_frame, textvariable=self.output_folder_var, width=60)
        self.output_folder_entry.grid(row=1, column=0, sticky=(tk.W, tk.E), padx=(0, 10), pady=3)

        ttk.Button(setup_frame, text="Select Output Folder", command=self.select_output_folder).grid(
            row=1, column=1, padx=(0, 5), pady=3
        )

        ttk.Label(
            setup_frame,
            text="Leave output folder empty to auto-create '<dataset>_processed'",
        ).grid(row=2, column=0, columnspan=2, sticky=tk.W, pady=(5, 0))

    def _setup_step2(self):
        self.square_padding_var = tk.BooleanVar(value=True)

        step2_frame = ttk.LabelFrame(self.main_frame, text="Step 2: Square Padding", padding="10")
        step2_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        step2_frame.grid_columnconfigure(1, weight=1)

        ttk.Checkbutton(step2_frame, text="Enable Square Padding", variable=self.square_padding_var).grid(
            row=0, column=0, sticky=tk.W, padx=5
        )

        self.status_step_2 = ttk.Label(step2_frame)
        self.status_step_2.grid(row=0, column=2, sticky=tk.E, padx=10)

        def update_status(*_):
            enabled = self.square_padding_var.get()
            self.status_step_2.config(
                text="✓ Enabled" if enabled else "⏸ Disabled",
                foreground="green" if enabled else "gray",
            )

        self.square_padding_var.trace_add("write", lambda *_: update_status())
        update_status()

    def _setup_step3(self):
        self.face_body_enabled_var = tk.BooleanVar(value=True)

        step3_frame = ttk.LabelFrame(self.main_frame, text="Step 3: Face and Body Identification", padding="10")
        step3_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        step3_frame.grid_columnconfigure(2, weight=1)

        ttk.Checkbutton(
            step3_frame,
            text="Enable Face and Body Identification",
            variable=self.face_body_enabled_var,
        ).grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)

        self.status_step_3 = ttk.Label(step3_frame)
        self.status_step_3.grid(row=0, column=3, sticky=tk.E, padx=10)

        self.crop_type_label = ttk.Label(step3_frame, text="Crop Type:")
        self.crop_type_label.grid(row=1, column=0, sticky=tk.W, padx=(0, 5), pady=2)

        self.crop_type_var = tk.StringVar(value="square")
        self.crop_type_menu = ttk.Combobox(
            step3_frame,
            textvariable=self.crop_type_var,
            state="readonly",
            values=["square", "square_expand", "maxspace"],
        )
        self.crop_type_menu.grid(row=1, column=1, sticky=tk.W, padx=5, pady=2)

        self.expand_ratio_label = ttk.Label(step3_frame, text="Expand Ratio:")
        self.expand_ratio_var = tk.DoubleVar(value=1.4)
        self.expand_ratio_scale = ttk.Scale(
            step3_frame,
            from_=1.0,
            to=2.0,
            variable=self.expand_ratio_var,
            orient=tk.HORIZONTAL,
            length=180,
        )
        self.expand_ratio_value_label = ttk.Label(step3_frame, text="1.4")

        def update_expand_ratio_label(*_):
            self.expand_ratio_value_label.config(text=f"{self.expand_ratio_var.get():.1f}")

        self.expand_ratio_var.trace_add("write", lambda *_: update_expand_ratio_label())

        self.detection_target_label = ttk.Label(step3_frame, text="Detection Target:")
        self.detection_target_label.grid(row=3, column=0, sticky=tk.W, padx=(0, 5), pady=2)

        self.detection_target_var = tk.StringVar(value="body_or_face")
        self.detection_target_menu = ttk.Combobox(
            step3_frame,
            textvariable=self.detection_target_var,
            state="readonly",
            values=["body_or_face", "face_only"],
        )
        self.detection_target_menu.grid(row=3, column=1, sticky=tk.W, padx=5, pady=2)

        self.method_label = ttk.Label(step3_frame, text="Method:")
        self.method_label.grid(row=4, column=0, sticky=tk.W, padx=(0, 5), pady=2)

        self.method_var = tk.StringVar(value="simple")
        self.method_menu = ttk.Combobox(
            step3_frame,
            textvariable=self.method_var,
            state="readonly",
            values=["simple", "yolo"],
        )
        self.method_menu.grid(row=4, column=1, sticky=tk.W, padx=5, pady=2)

        self.body_model_var = tk.StringVar(value="yolov8n")
        self.face_model_var = tk.StringVar(value="yolov8n-face-lindevs")

        self.body_label = ttk.Label(step3_frame, text="YOLO Body Model:")
        self.body_model_menu = ttk.Combobox(
            step3_frame,
            textvariable=self.body_model_var,
            state="readonly",
            values=["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"],
        )

        self.face_label = ttk.Label(step3_frame, text="YOLO Face Model:")
        self.face_model_menu = ttk.Combobox(
            step3_frame,
            textvariable=self.face_model_var,
            state="readonly",
            values=[
                "yolov8n-face-lindevs",
                "yolov8s-face-lindevs",
                "yolov8m-face-lindevs",
                "yolov8l-face-lindevs",
                "yolov8x-face-lindevs",
            ],
        )

        def update_yolo_dropdowns(*_):
            show_yolo = self.method_var.get() == "yolo" and self.face_body_enabled_var.get()

            if show_yolo:
                self.face_label.grid(row=6, column=0, sticky=tk.W, padx=(0, 5), pady=2)
                self.face_model_menu.grid(row=6, column=1, sticky=tk.W, padx=5, pady=2)

                if self.detection_target_var.get() == "body_or_face":
                    self.body_label.grid(row=5, column=0, sticky=tk.W, padx=(0, 5), pady=2)
                    self.body_model_menu.grid(row=5, column=1, sticky=tk.W, padx=5, pady=2)
                else:
                    self.body_label.grid_remove()
                    self.body_model_menu.grid_remove()
            else:
                self.body_label.grid_remove()
                self.body_model_menu.grid_remove()
                self.face_label.grid_remove()
                self.face_model_menu.grid_remove()

        def update_expand_ratio_visibility(*_):
            show = self.face_body_enabled_var.get() and self.crop_type_var.get() == "square_expand"
            if show:
                self.expand_ratio_label.grid(row=2, column=0, sticky=tk.W, padx=(0, 5), pady=2)
                self.expand_ratio_scale.grid(row=2, column=1, sticky=tk.W, padx=5, pady=2)
                self.expand_ratio_value_label.grid(row=2, column=2, sticky=tk.W, padx=5, pady=2)
            else:
                self.expand_ratio_label.grid_remove()
                self.expand_ratio_scale.grid_remove()
                self.expand_ratio_value_label.grid_remove()

        def update_step3_fields(*_):
            enabled = self.face_body_enabled_var.get()
            self.status_step_3.config(
                text="✓ Enabled" if enabled else "⏸ Disabled",
                foreground="green" if enabled else "gray",
            )

            widgets = [
                self.crop_type_label,
                self.crop_type_menu,
                self.detection_target_label,
                self.detection_target_menu,
                self.method_label,
                self.method_menu,
            ]

            if enabled:
                for widget in widgets:
                    widget.grid()
            else:
                for widget in widgets:
                    widget.grid_remove()

            update_expand_ratio_visibility()
            update_yolo_dropdowns()

        self.detection_target_var.trace_add("write", lambda *_: update_yolo_dropdowns())
        self.method_var.trace_add("write", lambda *_: update_yolo_dropdowns())
        self.face_body_enabled_var.trace_add("write", lambda *_: update_step3_fields())
        self.crop_type_var.trace_add("write", lambda *_: update_expand_ratio_visibility())

        update_expand_ratio_label()
        update_step3_fields()

    def _setup_step4(self):
        self.normalization_enabled_var = tk.BooleanVar(value=True)

        step4_frame = ttk.LabelFrame(self.main_frame, text="Step 4: Normalization", padding="10")
        step4_frame.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        step4_frame.grid_columnconfigure(1, weight=1)

        ttk.Checkbutton(step4_frame, text="Enable Normalization", variable=self.normalization_enabled_var).grid(
            row=0, column=0, sticky=tk.W, padx=5, pady=2
        )

        self.status_step_4 = ttk.Label(step4_frame)
        self.status_step_4.grid(row=0, column=2, sticky=tk.E, padx=10)

        self.norm_size_label = ttk.Label(step4_frame, text="Size:")
        self.norm_size_label.grid(row=1, column=0, sticky=tk.W, padx=(0, 5), pady=2)

        self.normalization_size_var = tk.StringVar(value="512")
        self.normalization_size_menu = ttk.Combobox(
            step4_frame,
            textvariable=self.normalization_size_var,
            state="readonly",
            values=["512", "768"],
        )
        self.normalization_size_menu.grid(row=1, column=1, sticky=tk.W, padx=5, pady=2)

        def update_status_4(*_):
            enabled = self.normalization_enabled_var.get()
            self.status_step_4.config(
                text="✓ Enabled" if enabled else "⏸ Disabled",
                foreground="green" if enabled else "gray",
            )

            if enabled:
                self.norm_size_label.grid()
                self.normalization_size_menu.grid()
            else:
                self.norm_size_label.grid_remove()
                self.normalization_size_menu.grid_remove()

        self.normalization_enabled_var.trace_add("write", lambda *_: update_status_4())
        update_status_4()

    def _setup_step5(self):
        self.caption_enabled_var = tk.BooleanVar(value=True)
        self.caption_skip_existing_var = tk.BooleanVar(value=True)

        self.caption_replace_enabled_var = tk.BooleanVar(value=False)
        self.caption_replace_word_var = tk.StringVar(value="")
        self.caption_replace_token_var = tk.StringVar(value="")
        self.caption_replace_case_sensitive_var = tk.BooleanVar(value=False)

        step5_frame = ttk.LabelFrame(self.main_frame, text="Step 5: Caption Generation", padding="10")
        step5_frame.grid(row=5, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        step5_frame.grid_columnconfigure(1, weight=1)

        ttk.Checkbutton(
            step5_frame,
            text="Enable Caption Generation",
            variable=self.caption_enabled_var,
        ).grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)

        self.status_step_5 = ttk.Label(step5_frame)
        self.status_step_5.grid(row=0, column=2, sticky=tk.E, padx=10)

        self.caption_mode_label = ttk.Label(step5_frame, text="Mode:")
        self.caption_mode_label.grid(row=1, column=0, sticky=tk.W, padx=(0, 5), pady=2)

        self.caption_mode_var = tk.StringVar(value="concise")
        self.caption_mode_menu = ttk.Combobox(
            step5_frame,
            textvariable=self.caption_mode_var,
            state="readonly",
            values=["concise", "descriptive"],
        )
        self.caption_mode_menu.grid(row=1, column=1, sticky=tk.W, padx=5, pady=2)

        self.caption_model_label = ttk.Label(step5_frame, text="Model:")
        self.caption_model_label.grid(row=2, column=0, sticky=tk.W, padx=(0, 5), pady=2)

        self.caption_model_var = tk.StringVar(value="blip-base")
        self.caption_model_menu = ttk.Combobox(
            step5_frame,
            textvariable=self.caption_model_var,
            state="readonly",
            values=[
                "blip-base",
                "blip-large",
                "blip2-flan-t5-xl",
                "blip2-opt-2.7b",
                "blip2-opt-6.7b",
            ],
        )
        self.caption_model_menu.grid(row=2, column=1, sticky=tk.W, padx=5, pady=2)

        self.caption_max_image_size_label = ttk.Label(step5_frame, text="Max Image Size:")
        self.caption_max_image_size_label.grid(row=3, column=0, sticky=tk.W, padx=(0, 5), pady=2)

        self.caption_max_image_size_var = tk.StringVar(value="1024")
        self.caption_max_image_size_menu = ttk.Combobox(
            step5_frame,
            textvariable=self.caption_max_image_size_var,
            state="readonly",
            values=["512", "768", "1024", "1280", "1536", "2048"],
        )
        self.caption_max_image_size_menu.grid(row=3, column=1, sticky=tk.W, padx=5, pady=2)

        self.caption_skip_existing_check = ttk.Checkbutton(
            step5_frame,
            text="Skip existing caption .txt files",
            variable=self.caption_skip_existing_var,
        )
        self.caption_skip_existing_check.grid(row=4, column=0, columnspan=2, sticky=tk.W, padx=5, pady=2)

        self.caption_replace_enabled_check = ttk.Checkbutton(
            step5_frame,
            text="Replace a word in generated captions with a custom token",
            variable=self.caption_replace_enabled_var,
        )
        self.caption_replace_enabled_check.grid(row=5, column=0, columnspan=2, sticky=tk.W, padx=5, pady=(8, 2))

        self.caption_replace_word_label = ttk.Label(step5_frame, text="Word to replace:")
        self.caption_replace_word_entry = ttk.Entry(step5_frame, textvariable=self.caption_replace_word_var, width=30)
        self.caption_replace_token_label = ttk.Label(step5_frame, text="Custom token:")
        self.caption_replace_token_entry = ttk.Entry(step5_frame, textvariable=self.caption_replace_token_var, width=30)
        self.caption_replace_case_sensitive_check = ttk.Checkbutton(
            step5_frame,
            text="Case sensitive replacement",
            variable=self.caption_replace_case_sensitive_var,
        )

        self.caption_replace_word_label.grid(row=6, column=0, sticky=tk.W, padx=(0, 5), pady=2)
        self.caption_replace_word_entry.grid(row=6, column=1, sticky=(tk.W, tk.E), padx=5, pady=2)
        self.caption_replace_token_label.grid(row=7, column=0, sticky=tk.W, padx=(0, 5), pady=2)
        self.caption_replace_token_entry.grid(row=7, column=1, sticky=(tk.W, tk.E), padx=5, pady=2)
        self.caption_replace_case_sensitive_check.grid(row=8, column=0, columnspan=2, sticky=tk.W, padx=5, pady=2)

        def update_replace_fields(*_):
            show = self.caption_enabled_var.get() and self.caption_replace_enabled_var.get()
            widgets = [
                self.caption_replace_word_label,
                self.caption_replace_word_entry,
                self.caption_replace_token_label,
                self.caption_replace_token_entry,
                self.caption_replace_case_sensitive_check,
            ]
            if show:
                for widget in widgets:
                    widget.grid()
            else:
                for widget in widgets:
                    widget.grid_remove()

        def update_status_5(*_):
            enabled = self.caption_enabled_var.get()
            self.status_step_5.config(
                text="✓ Enabled" if enabled else "⏸ Disabled",
                foreground="green" if enabled else "gray",
            )

            widgets = [
                self.caption_mode_label,
                self.caption_mode_menu,
                self.caption_model_label,
                self.caption_model_menu,
                self.caption_max_image_size_label,
                self.caption_max_image_size_menu,
                self.caption_skip_existing_check,
                self.caption_replace_enabled_check,
            ]

            if enabled:
                for widget in widgets:
                    widget.grid()
            else:
                for widget in widgets:
                    widget.grid_remove()

            update_replace_fields()

        self.caption_enabled_var.trace_add("write", lambda *_: update_status_5())
        self.caption_replace_enabled_var.trace_add("write", lambda *_: update_replace_fields())
        update_status_5()

    def _setup_bottom_controls(self):
        button_frame = ttk.Frame(self.main_frame)
        button_frame.grid(row=6, column=0, columnspan=2, pady=20)

        ttk.Button(button_frame, text="Generate Training Set", command=self.run_all).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Reset", command=self.reset_all).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Help / FAQ", command=self.show_help_window).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Exit", command=self.root.quit).pack(side=tk.LEFT, padx=5)

    def show_help_window(self):
        import os
        import tkinter.font as tkfont
        from .markdown_formatter import SimpleMarkdownText

        help_win = tk.Toplevel(self.root)
        help_win.title("Help / FAQ")
        help_win.geometry("900x1250")
        help_win.resizable(True, True)

        default_font = tkfont.nametofont("TkDefaultFont")
        text = SimpleMarkdownText(help_win, wrap=tk.WORD, font=default_font)
        text.pack(expand=True, fill=tk.BOTH, padx=10, pady=10)

        md_path = os.path.join(os.path.dirname(__file__), "../../docs/help_faq_data_preparation.md")
        try:
            with open(md_path, "r", encoding="utf-8") as f:
                help_content = f.read()
        except Exception as e:
            help_content = f"Help content could not be loaded.\n\nError: {e}"

        text.insert_markdown(help_content)
        text.config(state="disabled")
        ttk.Button(help_win, text="Close", command=help_win.destroy).pack(pady=10)

    def select_dataset_folder(self):
        folder_selected = filedialog.askdirectory(title="Select Dataset Folder")
        if folder_selected:
            folder = str(Path(folder_selected))
            self.dataset_folder = folder
            self.dataset_folder_var.set(folder)

            # If output is empty, auto-suggest a default
            if not self.output_folder_var.get().strip():
                self.output_folder_var.set(self._build_default_output_path(folder))

            messagebox.showinfo("Dataset Folder Selected", f"Selected folder:\n{folder}")

    def select_output_folder(self):
        folder_selected = filedialog.askdirectory(title="Select Output Folder")
        if folder_selected:
            folder = str(Path(folder_selected))
            self.output_folder = folder
            self.output_folder_var.set(folder)
            messagebox.showinfo("Output Folder Selected", f"Selected output folder:\n{folder}")

    def _build_default_output_path(self, dataset_folder: str) -> str:
        base = Path(dataset_folder)
        suffix = "_processed"
        if self.face_body_enabled_var.get() and self.detection_target_var.get() == "face_only":
            suffix += "_face"
        return str(base.parent / f"{base.name}{suffix}")

    def _get_selected_steps(self) -> list[int]:
        steps_to_run = []
        if self.square_padding_var.get():
            steps_to_run.append(1)
        if self.face_body_enabled_var.get():
            steps_to_run.append(2)
        if self.normalization_enabled_var.get():
            steps_to_run.append(3)
        if self.caption_enabled_var.get():
            steps_to_run.append(4)
        return steps_to_run

    def _get_pipeline_config(self) -> dict:
        step2_variant = self.method_var.get()
        step2_enabled = self.face_body_enabled_var.get()
        caption_replace_enabled = self.caption_replace_enabled_var.get() and self.caption_enabled_var.get()

        return {
            "step2_variant": step2_variant,
            "step2_crop_type": self.crop_type_var.get() if step2_enabled else "square",
            "step2_expand_ratio": round(self.expand_ratio_var.get(), 1) if step2_enabled else 1.4,
            "step2_model_body": self.body_model_var.get() if step2_variant == "yolo" else "yolov8n",
            "step2_model_face": self.face_model_var.get() if step2_variant == "yolo" else "dlib",
            "step2_detection_target": self.detection_target_var.get() if step2_enabled else "body_or_face",
            "step3_size": int(self.normalization_size_var.get()) if self.normalization_enabled_var.get() else 512,
            "step4_mode": self.caption_mode_var.get() if self.caption_enabled_var.get() else "concise",
            "step4_model": self.caption_model_var.get() if self.caption_enabled_var.get() else "blip-base",
            "step4_max_image_size": int(self.caption_max_image_size_var.get()) if self.caption_enabled_var.get() else 1024,
            "step4_skip_existing": self.caption_skip_existing_var.get(),
            "step4_replace_word": self.caption_replace_word_var.get().strip() if caption_replace_enabled else None,
            "step4_replace_token": self.caption_replace_token_var.get().strip() if caption_replace_enabled else None,
            "step4_replace_word_case_sensitive": self.caption_replace_case_sensitive_var.get() if caption_replace_enabled else False,
        }

    def run_all(self):
        dataset_folder = self.dataset_folder_var.get().strip()
        output_folder = self.output_folder_var.get().strip()

        if not dataset_folder:
            messagebox.showwarning("Warning", "Please select or enter a dataset folder first.")
            return

        dataset_path = Path(dataset_folder)
        if not dataset_path.exists() or not dataset_path.is_dir():
            messagebox.showerror("Error", f"Dataset folder does not exist:\n{dataset_folder}")
            return

        if not output_folder:
            output_folder = self._build_default_output_path(dataset_folder)
            self.output_folder_var.set(output_folder)

        steps_to_run = self._get_selected_steps()
        if not steps_to_run:
            messagebox.showwarning("Warning", "No steps are enabled. Please enable at least one step.")
            return

        if self.caption_enabled_var.get() and self.caption_replace_enabled_var.get():
            replace_word = self.caption_replace_word_var.get().strip()
            replace_token = self.caption_replace_token_var.get().strip()

            if not replace_word:
                messagebox.showwarning("Warning", "Please enter the word to replace in captions.")
                return

            if not replace_token:
                messagebox.showwarning("Warning", "Please enter the custom token to use in captions.")
                return

        try:
            config = self._get_pipeline_config()
            processor = DataPreparationPipeline(**config)

            messagebox.showinfo(
                "Processing",
                f"Running steps {steps_to_run}\n\nInput:\n{dataset_folder}\n\nOutput:\n{output_folder}"
            )

            processor.run(
                input_path=str(dataset_path),
                output_path=str(Path(output_folder)),
                steps_to_run=steps_to_run,
            )

            messagebox.showinfo("Success", "Processing completed successfully!")
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred:\n{e}")

    def reset_all(self):
        for i in range(2, 6):
            status_label = getattr(self, f"status_step_{i}", None)
            if status_label:
                status_label.config(text="⏸ Pending", foreground="gray")

        self.square_padding_var.set(True)
        self.face_body_enabled_var.set(True)
        self.normalization_enabled_var.set(True)
        self.caption_enabled_var.set(True)
        self.caption_skip_existing_var.set(True)

        self.crop_type_var.set("square")
        self.expand_ratio_var.set(1.4)
        self.method_var.set("simple")
        self.body_model_var.set("yolov8n")
        self.face_model_var.set("yolov8n-face-lindevs")
        self.detection_target_var.set("body_or_face")
        self.normalization_size_var.set("512")
        self.caption_mode_var.set("concise")
        self.caption_model_var.set("blip-base")
        self.caption_max_image_size_var.set("1024")
        self.caption_replace_enabled_var.set(False)
        self.caption_replace_word_var.set("")
        self.caption_replace_token_var.set("")
        self.caption_replace_case_sensitive_var.set(False)

        self.dataset_folder = None
        self.output_folder = None
        self.dataset_folder_var.set("")
        self.output_folder_var.set("")


if __name__ == "__main__":
    root = tk.Tk()
    app = TextualInversionDataPreparationUI(root)
    root.mainloop()
