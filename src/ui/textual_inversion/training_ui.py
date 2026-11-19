import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from .defaults import DEFAULTS
from .fields import get_sections
from . import lr
from . import settings
from . import training_session


class TextualInversionTrainingUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Stable Diffusion Textual Inversion Training")
        self.root.geometry("1300x1000")

        self._current_runner = None
        self._current_log_window = None

        self.canvas = None
        self.v_scrollbar = None
        self._canvas_window = None

        self._dynamic_widgets = {}
        self._lr_sync_guard = False
        self._lr_preview_widgets = {}
        self._lr_preview_after_id = None

        self._init_vars()
        lr.init_plotting(self)
        self.setup_ui()
        lr.setup_lr_sync(self)
        lr.setup_lr_preview_traces(self)
        lr.schedule_lr_preview_update(self)

        self.root.protocol("WM_DELETE_WINDOW", self.on_main_window_close)

    def _init_vars(self):
        from src.logic.session_state import get_last_value
        from .presets import get_recommended_preset

        saved_dataset = get_last_value("train_dataset_folder", DEFAULTS["dataset_folder"])
        saved_output = get_last_value("train_output_dir", DEFAULTS["output_dir"])
        saved_token = get_last_value("train_placeholder_token", DEFAULTS["placeholder_token"])
        saved_model = get_last_value("train_model_family", DEFAULTS["model_family"])

        self.recommended_preset = get_recommended_preset()
        self.preset_profile_var = tk.StringVar(value=self.recommended_preset)
        self.dataset_folder_var = tk.StringVar(value=saved_dataset if os.path.exists(saved_dataset) else "")
        self.output_dir_var = tk.StringVar(value=saved_output)
        self.model_family_var = tk.StringVar(value=saved_model)
        self.pretrained_model_var = tk.StringVar(value=DEFAULTS["pretrained_model"])
        self.placeholder_token_var = tk.StringVar(value=saved_token)
        self.initializer_token_var = tk.StringVar(value=DEFAULTS["initializer_token"])

        self.learning_rate_var = tk.DoubleVar(value=DEFAULTS["learning_rate"])
        self.train_batch_size_var = tk.IntVar(value=DEFAULTS["train_batch_size"])
        self.max_train_steps_var = tk.IntVar(value=DEFAULTS["max_train_steps"])
        self.num_train_epochs_var = tk.IntVar(value=DEFAULTS["num_train_epochs"])
        self.early_stopping_patience_var = tk.IntVar(value=DEFAULTS["early_stopping_patience"])
        self.early_stopping_min_delta_var = tk.DoubleVar(value=DEFAULTS["early_stopping_min_delta"])
        self.seed_var = tk.IntVar(value=DEFAULTS["seed"])
        self.num_workers_var = tk.IntVar(value=DEFAULTS["num_workers"])

        self.weight_decay_var = tk.DoubleVar(value=DEFAULTS["weight_decay"])
        self.adam_beta1_var = tk.DoubleVar(value=DEFAULTS["adam_beta1"])
        self.adam_beta2_var = tk.DoubleVar(value=DEFAULTS["adam_beta2"])
        self.adam_epsilon_var = tk.DoubleVar(value=DEFAULTS["adam_epsilon"])

        self.gradient_accumulation_steps_var = tk.IntVar(value=DEFAULTS["gradient_accumulation_steps"])
        self.max_grad_norm_var = tk.DoubleVar(value=DEFAULTS["max_grad_norm"])

        self.resolution_var = tk.IntVar(value=DEFAULTS["resolution"])
        self.center_crop_var = tk.BooleanVar(value=DEFAULTS["center_crop"])
        self.disable_placeholder_injection_var = tk.BooleanVar(value=DEFAULTS["disable_placeholder_injection"])
        self.caption_prefix_var = tk.StringVar(value=DEFAULTS["caption_prefix"])
        self.repeats_var = tk.IntVar(value=DEFAULTS["repeats"])

        self.mixed_precision_var = tk.StringVar(value=DEFAULTS["mixed_precision"])

        self.lr_scheduler_var = tk.StringVar(value=DEFAULTS["lr_scheduler"])
        self.lr_warmup_steps_var = tk.IntVar(value=DEFAULTS["lr_warmup_steps"])
        self.lr_num_cycles_var = tk.IntVar(value=DEFAULTS["lr_num_cycles"])

        self.lr_start_var = tk.StringVar(value=DEFAULTS["lr_start"])
        self.lr_end_var = tk.StringVar(value=DEFAULTS["lr_end"])
        self.lr_warmup_start_var = tk.StringVar(value=DEFAULTS["lr_warmup_start"])

        self.lr_start_factor_var = tk.StringVar(value=DEFAULTS["lr_start_factor"])
        self.lr_end_factor_var = tk.StringVar(value=DEFAULTS["lr_end_factor"])
        self.lr_warmup_start_factor_var = tk.StringVar(value=DEFAULTS["lr_warmup_start_factor"])
        self.lr_polynomial_power_var = tk.DoubleVar(value=DEFAULTS["lr_polynomial_power"])

        self.logging_steps_var = tk.IntVar(value=DEFAULTS["logging_steps"])
        self.save_steps_var = tk.IntVar(value=DEFAULTS["save_steps"])
        self.preview_steps_var = tk.IntVar(value=DEFAULTS["preview_steps"])

        self.preview_prompt_var = tk.StringVar(value=DEFAULTS["preview_prompt"])
        self.preview_inference_steps_var = tk.IntVar(value=DEFAULTS["preview_inference_steps"])
        self.preview_guidance_scale_var = tk.DoubleVar(value=DEFAULTS["preview_guidance_scale"])

        self.validation_samples_to_check_var = tk.IntVar(value=DEFAULTS["validation_samples_to_check"])

        self.enable_attention_slicing_var = tk.BooleanVar(value=DEFAULTS["enable_attention_slicing"])
        self.enable_vae_slicing_var = tk.BooleanVar(value=DEFAULTS["enable_vae_slicing"])
        self.enable_vae_tiling_var = tk.BooleanVar(value=DEFAULTS["enable_vae_tiling"])
        self.enable_xformers_var = tk.BooleanVar(value=DEFAULTS["enable_xformers"])
        self.save_best_on_improve_var = tk.BooleanVar(value=DEFAULTS.get("save_best_on_improve", True))
        self.cache_latents_var = tk.BooleanVar(value=DEFAULTS.get("cache_latents", True))

    def on_model_family_changed(self, *_args):
        family = self.model_family_var.get().strip()

        if family == "sdxl":
            if self.pretrained_model_var.get().strip() in ("", "runwayml/stable-diffusion-v1-5"):
                self.pretrained_model_var.set("stabilityai/stable-diffusion-xl-base-1.0")
            if self.resolution_var.get() < 1024:
                self.resolution_var.set(1024)
        else:
            if self.pretrained_model_var.get().strip() in ("", "stabilityai/stable-diffusion-xl-base-1.0"):
                self.pretrained_model_var.set("runwayml/stable-diffusion-v1-5")
            if self.resolution_var.get() == 1024:
                self.resolution_var.set(512)

        lr.schedule_lr_preview_update(self)

    def _add_field(self, parent, row, field):
        label = field["label"]
        var = field["var"]
        width = field["width"]
        browse_func = field.get("browse")
        help_text = field.get("help", "")
        field_type = field.get("type", "entry")

        label_widget = ttk.Label(parent, text=label)
        label_widget.grid(row=row, column=0, sticky=tk.W, padx=(0, 5), pady=2)

        if field_type == "combo":
            widget = ttk.Combobox(
                parent,
                textvariable=var,
                values=field["values"],
                width=width,
                state="readonly"
            )
        else:
            widget = ttk.Entry(parent, textvariable=var, width=width)

        widget.grid(row=row, column=1, padx=(0, 5), pady=2, sticky=tk.W)

        browse_button = None
        if browse_func:
            browse_button = ttk.Button(parent, text="Browse", command=browse_func)
            browse_button.grid(row=row, column=2, padx=(0, 5), pady=2)

        help_widget = ttk.Label(parent, text=help_text)
        help_widget.grid(row=row, column=3, sticky=tk.W, padx=(5, 0), pady=2)

        return {
            "label": label_widget,
            "input": widget,
            "browse": browse_button,
            "help": help_widget,
            "row": row,
            "parent": parent,
        }

    def _add_inline_lr_field(self, parent, row, label_text, abs_var, factor_var, help_text):
        label_widget = ttk.Label(parent, text=label_text)
        label_widget.grid(row=row, column=0, sticky=tk.W, padx=(0, 5), pady=2)

        inline_frame = ttk.Frame(parent)
        inline_frame.grid(row=row, column=1, padx=(0, 5), pady=2, sticky=tk.W)

        abs_label = ttk.Label(inline_frame, text="Abs")
        abs_label.pack(side=tk.LEFT)

        abs_entry = ttk.Entry(inline_frame, textvariable=abs_var, width=14)
        abs_entry.pack(side=tk.LEFT, padx=(4, 12))

        factor_label = ttk.Label(inline_frame, text="Factor")
        factor_label.pack(side=tk.LEFT)

        factor_entry = ttk.Entry(inline_frame, textvariable=factor_var, width=12)
        factor_entry.pack(side=tk.LEFT, padx=(4, 0))

        help_widget = ttk.Label(parent, text=help_text)
        help_widget.grid(row=row, column=3, sticky=tk.W, padx=(5, 0), pady=2)

        self._dynamic_widgets[label_text] = {
            "label": label_widget,
            "input": inline_frame,
            "browse": None,
            "help": help_widget,
            "row": row,
            "parent": parent,
        }

    def _setup_bottom_controls(self):
        button_frame = ttk.Frame(self.main_frame)
        button_frame.grid(row=self.button_frame_row, column=0, columnspan=2, pady=20)

        self.start_button = ttk.Button(button_frame, text="Start Training", command=self.run_all)
        self.start_button.pack(side=tk.LEFT, padx=5)

        self.stop_button = ttk.Button(button_frame, text="Stop Training", command=self.stop_training)
        self.stop_button.pack(side=tk.LEFT, padx=5)

        ttk.Button(button_frame, text="Load Settings JSON", command=self.load_settings_from_json).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Reset", command=self.reset_all).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Help / FAQ", command=self.show_help_window).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Exit", command=self.on_main_window_close).pack(side=tk.LEFT, padx=5)

    def _build_args(self):
        return settings.build_args(self)

    def load_settings_from_json(self):
        settings.load_settings_from_json(self)

    def reset_all(self):
        settings.reset_all(self)

    def run_all(self):
        training_session.run_all(self)

    def stop_training(self):
        training_session.stop_training(self)

    def _poll_runner_finished(self):
        training_session.poll_runner_finished(self)

    def setup_ui(self):
        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)

        container = ttk.Frame(self.root)
        container.grid(row=0, column=0, sticky="nsew")

        self.canvas = tk.Canvas(container, borderwidth=0, highlightthickness=0)
        self.v_scrollbar = ttk.Scrollbar(container, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.v_scrollbar.set)

        self.v_scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.main_frame = ttk.Frame(self.canvas, padding="10")
        self._canvas_window = self.canvas.create_window((0, 0), window=self.main_frame, anchor="nw")

        def on_frame_configure(event=None):
            self.canvas.configure(scrollregion=self.canvas.bbox("all"))

        def on_canvas_configure(event):
            self.canvas.itemconfigure(self._canvas_window, width=event.width)

        def _on_mousewheel(event):
            if event.delta:
                self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
            else:
                if event.num == 4:
                    self.canvas.yview_scroll(-1, "units")
                elif event.num == 5:
                    self.canvas.yview_scroll(1, "units")

        def _bind_mousewheel(_event):
            self.canvas.bind_all("<MouseWheel>", _on_mousewheel)
            self.canvas.bind_all("<Button-4>", _on_mousewheel)
            self.canvas.bind_all("<Button-5>", _on_mousewheel)

        def _unbind_mousewheel(_event):
            self.canvas.unbind_all("<MouseWheel>")
            self.canvas.unbind_all("<Button-4>")
            self.canvas.unbind_all("<Button-5>")

        self.main_frame.bind("<Configure>", on_frame_configure)
        self.canvas.bind("<Configure>", on_canvas_configure)
        self.canvas.bind("<Enter>", _bind_mousewheel)
        self.canvas.bind("<Leave>", _unbind_mousewheel)

        title_label = ttk.Label(
            self.main_frame,
            text="Textual Inversion Embedding Manager",
            font=("Arial", 14, "bold")
        )
        title_label.grid(row=0, column=0, columnspan=2, pady=10)

        row_index = 1
        for section_title, section_fields in get_sections(self):
            frame = ttk.LabelFrame(self.main_frame, text=section_title, padding="10")
            frame.grid(row=row_index, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

            curr_row = 0
            for field in section_fields:
                widgets = self._add_field(frame, curr_row, field)
                self._dynamic_widgets[field["label"]] = widgets
                curr_row += 1
                if section_title == "Paths / Model" and field["label"] == "Dataset Folder:":
                    self.dataset_inspector_label = ttk.Label(frame, text="", font=("TkDefaultFont", 9))
                    self.dataset_inspector_label.grid(row=curr_row, column=1, columnspan=3, sticky=tk.W, padx=(0, 5), pady=(0, 2))
                    curr_row += 1

            row_index += 1

        scheduler_frame = ttk.LabelFrame(self.main_frame, text="LR Scheduler", padding="10")
        scheduler_frame.grid(row=row_index, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        scheduler_fields_basic = [
            {
                "label": "LR Scheduler:",
                "var": self.lr_scheduler_var,
                "width": 24,
                "help": "Learning rate schedule",
                "type": "combo",
                "values": ["constant", "constant_with_warmup", "linear", "cosine", "cosine_with_restarts", "polynomial"],
            },
            {
                "label": "LR Warmup Steps:",
                "var": self.lr_warmup_steps_var,
                "width": 12,
                "help": "Warmup steps before main LR schedule",
            },
        ]

        for i, field in enumerate(scheduler_fields_basic):
            widgets = self._add_field(scheduler_frame, i, field)
            self._dynamic_widgets[field["label"]] = widgets

        current_row = len(scheduler_fields_basic)

        self._add_inline_lr_field(
            scheduler_frame,
            current_row,
            "LR Start:",
            self.lr_start_var,
            self.lr_start_factor_var,
            "Absolute value and relative factor are kept in sync"
        )
        current_row += 1

        self._add_inline_lr_field(
            scheduler_frame,
            current_row,
            "LR End:",
            self.lr_end_var,
            self.lr_end_factor_var,
            "Absolute value and relative factor are kept in sync"
        )
        current_row += 1

        self._add_inline_lr_field(
            scheduler_frame,
            current_row,
            "LR Warmup Start:",
            self.lr_warmup_start_var,
            self.lr_warmup_start_factor_var,
            "Absolute value and relative factor are kept in sync"
        )
        current_row += 1

        widgets = self._add_field(
            scheduler_frame,
            current_row,
            {"label": "LR Num Cycles:", "var": self.lr_num_cycles_var, "width": 12, "help": "Used by cosine_with_restarts"}
        )
        self._dynamic_widgets["LR Num Cycles:"] = widgets
        current_row += 1

        widgets = self._add_field(
            scheduler_frame,
            current_row,
            {"label": "LR Polynomial Power:", "var": self.lr_polynomial_power_var, "width": 12, "help": "Used by polynomial schedule"}
        )
        self._dynamic_widgets["LR Polynomial Power:"] = widgets
        current_row += 1

        preview_frame = ttk.LabelFrame(self.main_frame, text="Projected Learning Rate Preview", padding="10")
        preview_frame.grid(row=row_index + 1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        if self._matplotlib_available:
            fig = self.Figure(figsize=(10, 3.5), dpi=100)
            ax = fig.add_subplot(111)
            ax.set_title("Projected Actual Learning Rate")
            ax.set_xlabel("Step")
            ax.set_ylabel("Learning Rate")
            ax.grid(True, alpha=0.3)
            (line,) = ax.plot([], [], color="green", linewidth=1.8)

            canvas = self.FigureCanvasTkAgg(fig, master=preview_frame)
            canvas_widget = canvas.get_tk_widget()
            canvas_widget.pack(fill=tk.BOTH, expand=True)

            summary_label = ttk.Label(
                preview_frame,
                text="Projected LR summary will appear here.",
                justify=tk.LEFT
            )
            summary_label.pack(anchor=tk.W, pady=(8, 0))

            self._lr_preview_widgets = {
                "frame": preview_frame,
                "fig": fig,
                "ax": ax,
                "line": line,
                "canvas": canvas,
                "summary_label": summary_label,
            }
        else:
            summary_label = ttk.Label(
                preview_frame,
                text="matplotlib is not installed, so LR preview graph is unavailable.",
                foreground="red",
                justify=tk.LEFT
            )
            summary_label.pack(anchor=tk.W)

            self._lr_preview_widgets = {
                "frame": preview_frame,
                "summary_label": summary_label,
            }

        row_index += 2

        tools_frame = ttk.LabelFrame(self.main_frame, text="Utilities", padding="10")
        tools_frame.grid(row=row_index, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        ttk.Button(tools_frame, text="Select Local Model Folder", command=self.select_pretrained_model_dir).grid(
            row=0, column=0, sticky=tk.W, pady=4, padx=5
        )
        ttk.Button(tools_frame, text="Set Workers to CPU Cores", command=self.set_workers_to_cpu).grid(
            row=0, column=1, sticky=tk.W, pady=4, padx=5
        )
        ttk.Button(tools_frame, text="Open Output Directory", command=self.open_output_dir).grid(
            row=0, column=2, sticky=tk.W, pady=4, padx=5
        )

        row_index += 1

        checks_frame = ttk.LabelFrame(self.main_frame, text="Options", padding="10")
        checks_frame.grid(row=row_index, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        ttk.Checkbutton(checks_frame, text="Center Crop", variable=self.center_crop_var).grid(row=0, column=0, sticky=tk.W, padx=5)
        ttk.Checkbutton(checks_frame, text="Disable Placeholder Injection", variable=self.disable_placeholder_injection_var).grid(row=0, column=1, sticky=tk.W, padx=5)
        ttk.Checkbutton(checks_frame, text="Enable Attention Slicing", variable=self.enable_attention_slicing_var).grid(row=0, column=2, sticky=tk.W, padx=5)
        ttk.Checkbutton(checks_frame, text="Enable VAE Slicing", variable=self.enable_vae_slicing_var).grid(row=1, column=0, sticky=tk.W, padx=5)
        ttk.Checkbutton(checks_frame, text="Enable VAE Tiling", variable=self.enable_vae_tiling_var).grid(row=1, column=1, sticky=tk.W, padx=5)
        ttk.Checkbutton(checks_frame, text="Enable xFormers", variable=self.enable_xformers_var).grid(row=1, column=2, sticky=tk.W, padx=5)
        ttk.Checkbutton(checks_frame, text="Save Best on Improvement", variable=self.save_best_on_improve_var).grid(row=2, column=0, sticky=tk.W, padx=5)
        ttk.Checkbutton(checks_frame, text="Pre-cache VAE Latents", variable=self.cache_latents_var).grid(row=2, column=1, sticky=tk.W, padx=5)

        row_index += 1
        self.button_frame_row = row_index
        self._setup_bottom_controls()

        self.lr_scheduler_var.trace_add("write", lambda *_: lr.update_lr_scheduler_visibility(self))
        self.model_family_var.trace_add("write", self.on_model_family_changed)
        self.dataset_folder_var.trace_add("write", lambda *_: self._schedule_dataset_inspection())
        self.preset_profile_var.trace_add("write", self._on_preset_changed)

        lr.update_lr_scheduler_visibility(self)
        self.on_model_family_changed()
        if getattr(self, "recommended_preset", None) and self.recommended_preset != "(Custom / Manual)":
            from .presets import apply_training_preset

            apply_training_preset(self, self.recommended_preset)
        if self.dataset_folder_var.get().strip():
            self._schedule_dataset_inspection()

    def _on_preset_changed(self, *_args):
        from .presets import apply_training_preset
        preset_name = self.preset_profile_var.get()
        if preset_name and preset_name != "(Custom / Manual)":
            apply_training_preset(self, preset_name)

    def _schedule_dataset_inspection(self):
        folder = self.dataset_folder_var.get().strip()
        if not folder or not hasattr(self, "dataset_inspector_label"):
            return

        def worker():
            from src.logic.image_utils import inspect_training_dataset_folder
            stats = inspect_training_dataset_folder(folder)

            def update_ui():
                if not self.root.winfo_exists() or not hasattr(self, "dataset_inspector_label"):
                    return
                if not stats["exists"]:
                    self.dataset_inspector_label.config(text="Directory does not exist", foreground="gray")
                elif stats["image_count"] == 0:
                    self.dataset_inspector_label.config(
                        text="⚠️ No supported images found in dataset folder",
                        foreground="#b35900",
                    )
                else:
                    total = stats["image_count"]
                    captioned = stats["captioned_count"]
                    if captioned == total:
                        self.dataset_inspector_label.config(
                            text=f"✓ Found {total} images with matching .txt captions (100% captioned)",
                            foreground="#006622",
                        )
                    else:
                        missing = stats["missing_caption_count"]
                        empty = stats.get("empty_caption_count", 0)
                        warn_details = []
                        if missing > 0:
                            warn_details.append(f"{missing} missing .txt")
                        if empty > 0:
                            warn_details.append(f"{empty} empty .txt")
                        details_str = ", ".join(warn_details)
                        self.dataset_inspector_label.config(
                            text=f"⚠️ {total} images found, but {details_str} caption files!",
                            foreground="#b35900",
                        )

            self.root.after(0, update_ui)

        import threading
        threading.Thread(target=worker, daemon=True).start()

    def set_workers_to_cpu(self):
        cpu_count = os.cpu_count() or 2
        self.num_workers_var.set(cpu_count)

    def select_output_dir(self):
        folder_selected = filedialog.askdirectory(title="Select Output Directory")
        if folder_selected:
            self.output_dir_var.set(folder_selected)
            from src.logic.session_state import set_last_value
            set_last_value("train_output_dir", folder_selected)

    def select_pretrained_model_dir(self):
        folder_selected = filedialog.askdirectory(title="Select Local Pretrained Model Folder")
        if folder_selected:
            self.pretrained_model_var.set(folder_selected)

    def select_dataset_folder(self):
        folder_selected = filedialog.askdirectory(title="Select Dataset Folder")
        if folder_selected:
            self.dataset_folder_var.set(folder_selected)
            from src.logic.session_state import set_last_value
            set_last_value("train_dataset_folder", folder_selected)
        lr.schedule_lr_preview_update(self)

    def open_output_dir(self):
        folder = self.output_dir_var.get().strip()
        if not folder or not os.path.exists(folder):
            messagebox.showinfo("Information", "Output directory does not exist yet.")
            return
        from src.logic.system_info import open_folder_in_file_manager
        open_folder_in_file_manager(folder)

    def show_help_window(self):
        import tkinter.font as tkfont
        try:
            from ..markdown_formatter import SimpleMarkdownText
        except ImportError:
            from markdown_formatter import SimpleMarkdownText

        help_win = tk.Toplevel(self.root)
        help_win.title("Help / FAQ")
        help_win.geometry("900x1250")
        help_win.resizable(True, True)

        default_font = tkfont.nametofont("TkDefaultFont")
        text = SimpleMarkdownText(help_win, wrap=tk.WORD, font=default_font)
        text.pack(expand=True, fill=tk.BOTH, padx=10, pady=10)

        md_path = os.path.join(os.path.dirname(__file__), "../../../docs/help_faq_train_textual_inversion.md")
        try:
            with open(md_path, "r", encoding="utf-8") as f:
                help_content = f.read()
        except Exception as e:
            help_content = f"Help content could not be loaded.\n\nError: {e}"

        text.insert_markdown(help_content)
        text.config(state="disabled")
        ttk.Button(help_win, text="Close", command=help_win.destroy).pack(pady=10)

    def on_main_window_close(self):
        if self._current_runner and self._current_runner.is_running():
            if not messagebox.askyesno("Exit", "Training is still running. Stop training and exit?"):
                return
            self._current_runner.stop()

        if self._current_log_window:
            try:
                self._current_log_window.destroy()
            except Exception:
                pass

        if self._lr_preview_after_id is not None:
            try:
                self.root.after_cancel(self._lr_preview_after_id)
            except Exception:
                pass

        try:
            self.root.unbind_all("<MouseWheel>")
            self.root.unbind_all("<Button-4>")
            self.root.unbind_all("<Button-5>")
        except Exception:
            pass

        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = TextualInversionTrainingUI(root)
    root.mainloop()
