import os
import json
import math
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from types import SimpleNamespace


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
        self._init_plotting()
        self.setup_ui()
        self._setup_lr_sync()
        self._setup_lr_preview_traces()
        self._schedule_lr_preview_update()

        self.root.protocol("WM_DELETE_WINDOW", self.on_main_window_close)

    def _init_vars(self):
        self.dataset_folder_var = tk.StringVar()
        self.output_dir_var = tk.StringVar(value="output_embedding")
        self.pretrained_model_var = tk.StringVar(value="runwayml/stable-diffusion-v1-5")
        self.placeholder_token_var = tk.StringVar()
        self.initializer_token_var = tk.StringVar()

        self.learning_rate_var = tk.DoubleVar(value=5e-4)
        self.train_batch_size_var = tk.IntVar(value=4)
        self.max_train_steps_var = tk.IntVar(value=1000)
        self.num_train_epochs_var = tk.IntVar(value=0)
        self.early_stopping_patience_var = tk.IntVar(value=0)
        self.early_stopping_min_delta_var = tk.DoubleVar(value=0.0)
        self.seed_var = tk.IntVar(value=42)
        self.num_workers_var = tk.IntVar(value=2)

        # Additional trainer args
        self.weight_decay_var = tk.DoubleVar(value=1e-2)
        self.adam_beta1_var = tk.DoubleVar(value=0.9)
        self.adam_beta2_var = tk.DoubleVar(value=0.999)
        self.adam_epsilon_var = tk.DoubleVar(value=1e-8)

        self.gradient_accumulation_steps_var = tk.IntVar(value=1)
        self.max_grad_norm_var = tk.DoubleVar(value=1.0)

        self.resolution_var = tk.IntVar(value=512)
        self.center_crop_var = tk.BooleanVar(value=False)
        self.disable_placeholder_injection_var = tk.BooleanVar(value=False)
        self.caption_prefix_var = tk.StringVar(value="a photo of")
        self.repeats_var = tk.IntVar(value=100)

        self.mixed_precision_var = tk.StringVar(value="fp16")

        self.lr_scheduler_var = tk.StringVar(value="constant_with_warmup")
        self.lr_warmup_steps_var = tk.IntVar(value=100)
        self.lr_num_cycles_var = tk.IntVar(value=1)

        # LR values: store absolute values as strings so blank is possible
        self.lr_start_var = tk.StringVar(value="0.0005")
        self.lr_end_var = tk.StringVar(value="0.0005")
        self.lr_warmup_start_var = tk.StringVar(value="0.0")

        # LR factors: also strings for nicer formatting and sync
        self.lr_start_factor_var = tk.StringVar(value="1.0")
        self.lr_end_factor_var = tk.StringVar(value="1.0")
        self.lr_warmup_start_factor_var = tk.StringVar(value="0.0")
        self.lr_polynomial_power_var = tk.DoubleVar(value=1.0)

        self.logging_steps_var = tk.IntVar(value=10)
        self.save_steps_var = tk.IntVar(value=200)
        self.preview_steps_var = tk.IntVar(value=100)

        self.preview_prompt_var = tk.StringVar(value="")
        self.preview_inference_steps_var = tk.IntVar(value=20)
        self.preview_guidance_scale_var = tk.DoubleVar(value=7.5)

        self.validation_samples_to_check_var = tk.IntVar(value=32)

        self.enable_attention_slicing_var = tk.BooleanVar(value=True)
        self.enable_vae_slicing_var = tk.BooleanVar(value=False)
        self.enable_vae_tiling_var = tk.BooleanVar(value=False)
        self.enable_xformers_var = tk.BooleanVar(value=False)

    def _init_plotting(self):
        self._matplotlib_available = False
        self.Figure = None
        self.FigureCanvasTkAgg = None
        try:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            self.Figure = Figure
            self.FigureCanvasTkAgg = FigureCanvasTkAgg
            self._matplotlib_available = True
        except Exception:
            self._matplotlib_available = False

    def _format_float(self, value):
        try:
            return f"{float(value):.10g}"
        except Exception:
            return str(value)

    def _parse_optional_float(self, value: str):
        value = (value or "").strip()
        if value == "":
            return None
        return float(value)

    def _parse_required_float(self, value: str):
        value = (value or "").strip()
        if value == "":
            raise ValueError("Value cannot be blank.")
        return float(value)

    def _sync_abs_from_factor(self, abs_var, factor_var):
        base_lr = self.learning_rate_var.get()
        if base_lr <= 0:
            return
        factor_text = factor_var.get().strip()
        if factor_text == "":
            return
        factor = float(factor_text)
        abs_var.set(self._format_float(base_lr * factor))

    def _sync_factor_from_abs(self, abs_var, factor_var):
        base_lr = self.learning_rate_var.get()
        if base_lr <= 0:
            return
        abs_text = abs_var.get().strip()
        if abs_text == "":
            return
        abs_value = float(abs_text)
        factor_var.set(self._format_float(abs_value / base_lr))

    def _sync_all_abs_from_base_and_factors(self):
        self._sync_abs_from_factor(self.lr_start_var, self.lr_start_factor_var)
        self._sync_abs_from_factor(self.lr_end_var, self.lr_end_factor_var)
        self._sync_abs_from_factor(self.lr_warmup_start_var, self.lr_warmup_start_factor_var)

    def _with_lr_sync_guard(self, fn):
        if self._lr_sync_guard:
            return
        self._lr_sync_guard = True
        try:
            fn()
        except Exception:
            pass
        finally:
            self._lr_sync_guard = False

    def _setup_lr_sync(self):
        def on_learning_rate_changed(*_):
            self._with_lr_sync_guard(self._sync_all_abs_from_base_and_factors)
            self._schedule_lr_preview_update()

        def on_lr_start_abs_changed(*_):
            self._with_lr_sync_guard(
                lambda: self._sync_factor_from_abs(self.lr_start_var, self.lr_start_factor_var)
            )
            self._schedule_lr_preview_update()

        def on_lr_start_factor_changed(*_):
            self._with_lr_sync_guard(
                lambda: self._sync_abs_from_factor(self.lr_start_var, self.lr_start_factor_var)
            )
            self._schedule_lr_preview_update()

        def on_lr_end_abs_changed(*_):
            self._with_lr_sync_guard(
                lambda: self._sync_factor_from_abs(self.lr_end_var, self.lr_end_factor_var)
            )
            self._schedule_lr_preview_update()

        def on_lr_end_factor_changed(*_):
            self._with_lr_sync_guard(
                lambda: self._sync_abs_from_factor(self.lr_end_var, self.lr_end_factor_var)
            )
            self._schedule_lr_preview_update()

        def on_lr_warmup_start_abs_changed(*_):
            self._with_lr_sync_guard(
                lambda: self._sync_factor_from_abs(self.lr_warmup_start_var, self.lr_warmup_start_factor_var)
            )
            self._schedule_lr_preview_update()

        def on_lr_warmup_start_factor_changed(*_):
            self._with_lr_sync_guard(
                lambda: self._sync_abs_from_factor(self.lr_warmup_start_var, self.lr_warmup_start_factor_var)
            )
            self._schedule_lr_preview_update()

        self.learning_rate_var.trace_add("write", on_learning_rate_changed)

        self.lr_start_var.trace_add("write", on_lr_start_abs_changed)
        self.lr_start_factor_var.trace_add("write", on_lr_start_factor_changed)

        self.lr_end_var.trace_add("write", on_lr_end_abs_changed)
        self.lr_end_factor_var.trace_add("write", on_lr_end_factor_changed)

        self.lr_warmup_start_var.trace_add("write", on_lr_warmup_start_abs_changed)
        self.lr_warmup_start_factor_var.trace_add("write", on_lr_warmup_start_factor_changed)

        self._sync_all_abs_from_base_and_factors()

    def _setup_lr_preview_traces(self):
        traced_vars = [
            self.learning_rate_var,
            self.lr_scheduler_var,
            self.lr_warmup_steps_var,
            self.lr_num_cycles_var,
            self.lr_start_var,
            self.lr_end_var,
            self.lr_warmup_start_var,
            self.lr_start_factor_var,
            self.lr_end_factor_var,
            self.lr_warmup_start_factor_var,
            self.lr_polynomial_power_var,
            self.max_train_steps_var,
            self.num_train_epochs_var,
            self.train_batch_size_var,
            self.gradient_accumulation_steps_var,
            self.repeats_var,
        ]
        for var in traced_vars:
            var.trace_add("write", lambda *_: self._schedule_lr_preview_update())

    def _schedule_lr_preview_update(self):
        if self._lr_preview_after_id is not None:
            try:
                self.root.after_cancel(self._lr_preview_after_id)
            except Exception:
                pass
        self._lr_preview_after_id = self.root.after(120, self._update_lr_preview)

    def _estimate_total_steps_for_preview(self):
        max_steps = self.max_train_steps_var.get()
        if max_steps and max_steps > 0:
            return max_steps

        epochs = self.num_train_epochs_var.get()
        if epochs and epochs > 0:
            batch_size = max(1, self.train_batch_size_var.get())
            grad_accum = max(1, self.gradient_accumulation_steps_var.get())
            repeats = max(1, self.repeats_var.get())

            dataset_dir = self.dataset_folder_var.get().strip()
            dataset_count = 0
            if dataset_dir and os.path.isdir(dataset_dir):
                try:
                    for fname in os.listdir(dataset_dir):
                        if fname.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")):
                            dataset_count += 1
                except Exception:
                    dataset_count = 0

            effective_samples = max(1, dataset_count * repeats) if dataset_count > 0 else max(1, repeats)
            dataloader_len = max(1, effective_samples // batch_size)
            updates_per_epoch = max(1, math.ceil(dataloader_len / grad_accum))
            return max(1, epochs * updates_per_epoch)

        return 1000

    def _resolve_preview_lr_config(self):
        base_lr = float(self.learning_rate_var.get())
        if base_lr <= 0:
            raise ValueError("Learning Rate must be > 0")

        lr_start = self._parse_optional_float(self.lr_start_var.get())
        lr_end = self._parse_optional_float(self.lr_end_var.get())
        lr_warmup_start = self._parse_optional_float(self.lr_warmup_start_var.get())

        lr_start_factor = self._parse_required_float(self.lr_start_factor_var.get())
        lr_end_factor = self._parse_required_float(self.lr_end_factor_var.get())
        lr_warmup_start_factor = self._parse_required_float(self.lr_warmup_start_factor_var.get())

        start = lr_start if lr_start is not None else base_lr * lr_start_factor
        end = lr_end if lr_end is not None else base_lr * lr_end_factor
        warmup_start = lr_warmup_start if lr_warmup_start is not None else base_lr * lr_warmup_start_factor

        if start < 0 or end < 0 or warmup_start < 0:
            raise ValueError("Learning rate values must be >= 0")

        return {
            "base_lr": base_lr,
            "start": start,
            "end": end,
            "warmup_start": warmup_start,
            "start_factor": start / base_lr,
            "end_factor": end / base_lr,
            "warmup_start_factor": warmup_start / base_lr,
        }

    def _interpolate_lr_factor(self, start, end, progress, mode, power=1.0):
        progress = min(max(progress, 0.0), 1.0)

        if mode == "linear":
            return start + (end - start) * progress

        if mode == "cosine":
            t = 0.5 * (1.0 - math.cos(math.pi * progress))
            return start + (end - start) * t

        if mode == "polynomial":
            t = progress ** power
            return start + (end - start) * t

        raise ValueError(f"Unknown interpolation mode: {mode}")

    def _compute_lr_curve(self, total_steps, scheduler_name, warmup_steps, num_cycles, start_factor, end_factor, warmup_start_factor, polynomial_power):
        lrs = []
        for step in range(total_steps):
            if warmup_steps > 0 and step < warmup_steps:
                warmup_progress = float(step) / float(max(1, warmup_steps))
                factor = self._interpolate_lr_factor(
                    warmup_start_factor,
                    start_factor,
                    warmup_progress,
                    mode="linear",
                )
            elif scheduler_name == "constant":
                factor = start_factor
            elif scheduler_name == "constant_with_warmup":
                factor = start_factor
            else:
                progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                progress = min(max(progress, 0.0), 1.0)

                if scheduler_name == "linear":
                    factor = self._interpolate_lr_factor(start_factor, end_factor, progress, mode="linear")
                elif scheduler_name == "cosine":
                    factor = self._interpolate_lr_factor(start_factor, end_factor, progress, mode="cosine")
                elif scheduler_name == "cosine_with_restarts":
                    if progress >= 1.0:
                        factor = end_factor
                    else:
                        cycle_progress = (progress * num_cycles) % 1.0
                        factor = self._interpolate_lr_factor(start_factor, end_factor, cycle_progress, mode="cosine")
                elif scheduler_name == "polynomial":
                    factor = self._interpolate_lr_factor(
                        start_factor,
                        end_factor,
                        progress,
                        mode="polynomial",
                        power=polynomial_power,
                    )
                else:
                    raise ValueError(f"Unknown lr_scheduler: {scheduler_name}")

            lrs.append(factor)

        return lrs

    def _update_lr_preview_summary(self, text, color=None):
        label = self._lr_preview_widgets.get("summary_label")
        if label is None:
            return
        label.config(text=text)
        if color:
            label.config(foreground=color)
        else:
            label.config(foreground="black")

    def _update_lr_preview(self):
        self._lr_preview_after_id = None

        if not self._matplotlib_available:
            self._update_lr_preview_summary(
                "matplotlib is not installed, so LR preview graph is unavailable.",
                color="red"
            )
            return

        try:
            total_steps = self._estimate_total_steps_for_preview()
            warmup_steps = max(0, int(self.lr_warmup_steps_var.get()))
            num_cycles = max(1, int(self.lr_num_cycles_var.get()))
            polynomial_power = float(self.lr_polynomial_power_var.get())
            scheduler_name = self.lr_scheduler_var.get().strip()

            lr_config = self._resolve_preview_lr_config()

            factors = self._compute_lr_curve(
                total_steps=total_steps,
                scheduler_name=scheduler_name,
                warmup_steps=warmup_steps,
                num_cycles=num_cycles,
                start_factor=lr_config["start_factor"],
                end_factor=lr_config["end_factor"],
                warmup_start_factor=lr_config["warmup_start_factor"],
                polynomial_power=polynomial_power,
            )
            actual_lrs = [lr_config["base_lr"] * factor for factor in factors]
            steps = list(range(total_steps))

            ax = self._lr_preview_widgets.get("ax")
            line = self._lr_preview_widgets.get("line")
            canvas = self._lr_preview_widgets.get("canvas")

            if ax is None or line is None or canvas is None:
                return

            line.set_data(steps, actual_lrs)
            ax.relim()
            ax.autoscale_view()
            ax.set_title("Projected Actual Learning Rate")
            ax.set_xlabel("Step")
            ax.set_ylabel("Learning Rate")
            ax.grid(True, alpha=0.3)
            canvas.draw_idle()

            summary = (
                f"Projected LR over {total_steps} steps | "
                f"warmup_start={lr_config['warmup_start']:.8g}, "
                f"start={lr_config['start']:.8g}, "
                f"end={lr_config['end']:.8g}, "
                f"min={min(actual_lrs):.8g}, "
                f"max={max(actual_lrs):.8g}"
            )
            self._update_lr_preview_summary(summary)

        except Exception as e:
            ax = self._lr_preview_widgets.get("ax")
            canvas = self._lr_preview_widgets.get("canvas")
            line = self._lr_preview_widgets.get("line")
            if ax is not None and line is not None and canvas is not None:
                line.set_data([], [])
                ax.cla()
                ax.set_title("Projected Actual Learning Rate")
                ax.set_xlabel("Step")
                ax.set_ylabel("Learning Rate")
                ax.grid(True, alpha=0.3)
                canvas.draw_idle()

            self._update_lr_preview_summary(f"LR preview unavailable: {e}", color="red")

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
        return SimpleNamespace(
            dataset_dir=self.dataset_folder_var.get().strip(),
            output_dir=self.output_dir_var.get().strip(),
            pretrained_model_name_or_path=self.pretrained_model_var.get().strip(),
            placeholder_token=self.placeholder_token_var.get().strip(),
            initializer_token=self.initializer_token_var.get().strip() or None,

            learning_rate=self.learning_rate_var.get(),
            train_batch_size=self.train_batch_size_var.get(),
            max_train_steps=self.max_train_steps_var.get(),
            num_train_epochs=self.num_train_epochs_var.get(),
            early_stopping_patience=self.early_stopping_patience_var.get(),
            early_stopping_min_delta=self.early_stopping_min_delta_var.get(),
            seed=self.seed_var.get(),
            num_workers=self.num_workers_var.get(),

            weight_decay=self.weight_decay_var.get(),
            adam_beta1=self.adam_beta1_var.get(),
            adam_beta2=self.adam_beta2_var.get(),
            adam_epsilon=self.adam_epsilon_var.get(),

            gradient_accumulation_steps=self.gradient_accumulation_steps_var.get(),
            max_grad_norm=self.max_grad_norm_var.get(),

            resolution=self.resolution_var.get(),
            center_crop=self.center_crop_var.get(),
            disable_placeholder_injection=self.disable_placeholder_injection_var.get(),
            caption_prefix=self.caption_prefix_var.get().strip(),
            repeats=self.repeats_var.get(),

            mixed_precision=self.mixed_precision_var.get().strip(),

            lr_scheduler=self.lr_scheduler_var.get().strip(),
            lr_warmup_steps=self.lr_warmup_steps_var.get(),
            lr_num_cycles=self.lr_num_cycles_var.get(),

            lr_start=self._parse_optional_float(self.lr_start_var.get()),
            lr_end=self._parse_optional_float(self.lr_end_var.get()),
            lr_warmup_start=self._parse_optional_float(self.lr_warmup_start_var.get()),

            lr_start_factor=self._parse_required_float(self.lr_start_factor_var.get()),
            lr_end_factor=self._parse_required_float(self.lr_end_factor_var.get()),
            lr_warmup_start_factor=self._parse_required_float(self.lr_warmup_start_factor_var.get()),
            lr_polynomial_power=self.lr_polynomial_power_var.get(),

            logging_steps=self.logging_steps_var.get(),
            save_steps=self.save_steps_var.get(),
            preview_steps=self.preview_steps_var.get(),

            preview_prompt=self.preview_prompt_var.get().strip() or None,
            preview_inference_steps=self.preview_inference_steps_var.get(),
            preview_guidance_scale=self.preview_guidance_scale_var.get(),

            validation_samples_to_check=self.validation_samples_to_check_var.get(),

            enable_attention_slicing=self.enable_attention_slicing_var.get(),
            enable_vae_slicing=self.enable_vae_slicing_var.get(),
            enable_vae_tiling=self.enable_vae_tiling_var.get(),
            enable_xformers=self.enable_xformers_var.get(),
        )

    def _poll_runner_finished(self):
        if self._current_runner and self._current_runner.is_running():
            self.root.after(200, self._poll_runner_finished)
        else:
            self.start_button.config(state=tk.NORMAL)

    def _apply_settings_dict(self, settings: dict):
        field_map = {
            "dataset_dir": self.dataset_folder_var,
            "output_dir": self.output_dir_var,
            "pretrained_model_name_or_path": self.pretrained_model_var,
            "placeholder_token": self.placeholder_token_var,
            "initializer_token": self.initializer_token_var,

            "learning_rate": self.learning_rate_var,
            "train_batch_size": self.train_batch_size_var,
            "max_train_steps": self.max_train_steps_var,
            "num_train_epochs": self.num_train_epochs_var,
            "early_stopping_patience": self.early_stopping_patience_var,
            "early_stopping_min_delta": self.early_stopping_min_delta_var,
            "seed": self.seed_var,
            "num_workers": self.num_workers_var,

            "weight_decay": self.weight_decay_var,
            "adam_beta1": self.adam_beta1_var,
            "adam_beta2": self.adam_beta2_var,
            "adam_epsilon": self.adam_epsilon_var,

            "gradient_accumulation_steps": self.gradient_accumulation_steps_var,
            "max_grad_norm": self.max_grad_norm_var,

            "resolution": self.resolution_var,
            "center_crop": self.center_crop_var,
            "disable_placeholder_injection": self.disable_placeholder_injection_var,
            "caption_prefix": self.caption_prefix_var,
            "repeats": self.repeats_var,

            "mixed_precision": self.mixed_precision_var,

            "lr_scheduler": self.lr_scheduler_var,
            "lr_warmup_steps": self.lr_warmup_steps_var,
            "lr_num_cycles": self.lr_num_cycles_var,

            "lr_start": self.lr_start_var,
            "lr_end": self.lr_end_var,
            "lr_warmup_start": self.lr_warmup_start_var,

            "lr_start_factor": self.lr_start_factor_var,
            "lr_end_factor": self.lr_end_factor_var,
            "lr_warmup_start_factor": self.lr_warmup_start_factor_var,
            "lr_polynomial_power": self.lr_polynomial_power_var,

            "logging_steps": self.logging_steps_var,
            "save_steps": self.save_steps_var,
            "preview_steps": self.preview_steps_var,

            "preview_prompt": self.preview_prompt_var,
            "preview_inference_steps": self.preview_inference_steps_var,
            "preview_guidance_scale": self.preview_guidance_scale_var,

            "validation_samples_to_check": self.validation_samples_to_check_var,

            "enable_attention_slicing": self.enable_attention_slicing_var,
            "enable_vae_slicing": self.enable_vae_slicing_var,
            "enable_vae_tiling": self.enable_vae_tiling_var,
            "enable_xformers": self.enable_xformers_var,
        }

        self._lr_sync_guard = True
        try:
            for key, var in field_map.items():
                if key not in settings:
                    continue

                value = settings[key]

                if isinstance(var, tk.StringVar):
                    var.set("" if value is None else str(value))
                elif isinstance(var, tk.BooleanVar):
                    var.set(bool(value))
                elif isinstance(var, tk.IntVar):
                    if value is None or value == "":
                        continue
                    var.set(int(value))
                elif isinstance(var, tk.DoubleVar):
                    if value is None or value == "":
                        continue
                    var.set(float(value))
                else:
                    var.set(value)
        finally:
            self._lr_sync_guard = False

        self._with_lr_sync_guard(self._sync_all_abs_from_base_and_factors)
        self._schedule_lr_preview_update()

    def _set_widget_visibility(self, field_label, show):
        widgets = self._dynamic_widgets.get(field_label)
        if not widgets:
            return

        for key in ("label", "input", "browse", "help"):
            w = widgets.get(key)
            if w is None:
                continue
            if show:
                w.grid()
            else:
                w.grid_remove()

    def _update_lr_scheduler_visibility(self, *args):
        scheduler = self.lr_scheduler_var.get().strip()

        self._set_widget_visibility("LR Num Cycles:", scheduler == "cosine_with_restarts")
        self._set_widget_visibility("LR Polynomial Power:", scheduler == "polynomial")
        self._schedule_lr_preview_update()

    def load_settings_from_json(self):
        file_path = filedialog.askopenfilename(
            title="Load Settings JSON",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if not file_path:
            return

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                settings = json.load(f)
        except Exception as e:
            messagebox.showerror("Load Error", f"Could not load JSON file.\n\nError: {e}")
            return

        if not isinstance(settings, dict):
            messagebox.showerror("Invalid JSON", "The JSON root must be an object/dictionary.")
            return

        try:
            self._apply_settings_dict(settings)
            messagebox.showinfo("Settings Loaded", f"Settings loaded successfully from:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Apply Error", f"Could not apply settings.\n\nError: {e}")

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

        # ---------- Section definitions ----------
        paths_fields = [
            {"label": "Dataset Folder:", "var": self.dataset_folder_var, "width": 40, "browse": self.select_dataset_folder, "help": "Folder with images and optional .txt captions"},
            {"label": "Output Dir:", "var": self.output_dir_var, "width": 40, "browse": self.select_output_dir, "help": "Where to save outputs"},
            {"label": "Pretrained Model:", "var": self.pretrained_model_var, "width": 40, "browse": None, "help": "HuggingFace SD 1.5 model id or local path"},
            {"label": "Placeholder Token:", "var": self.placeholder_token_var, "width": 30, "browse": None, "help": "Token to train, e.g. <my_token>"},
            {"label": "Initializer Token:", "var": self.initializer_token_var, "width": 30, "browse": None, "help": "Existing token to initialize from, e.g. dog"},
        ]

        training_fields = [
            {"label": "Learning Rate:", "var": self.learning_rate_var, "width": 12, "help": "Optimizer base learning rate"},
            {"label": "Train Batch Size:", "var": self.train_batch_size_var, "width": 12, "help": "Batch size for training", "type": "combo", "values": [1, 2, 4, 8, 16]},
            {"label": "Max Train Steps:", "var": self.max_train_steps_var, "width": 12, "help": "If > 0, overrides epochs"},
            {"label": "Num Train Epochs:", "var": self.num_train_epochs_var, "width": 12, "help": "Used if max_train_steps <= 0"},
            {"label": "Repeats:", "var": self.repeats_var, "width": 12, "help": "Virtual dataset repetition count"},
            {"label": "Seed:", "var": self.seed_var, "width": 12, "help": "Random seed for reproducibility"},
            {"label": "Num Workers:", "var": self.num_workers_var, "width": 12, "help": "Dataloader workers"},
        ]

        optimizer_fields = [
            {"label": "Weight Decay:", "var": self.weight_decay_var, "width": 12, "help": "AdamW weight decay"},
            {"label": "Adam Beta1:", "var": self.adam_beta1_var, "width": 12, "help": "AdamW beta1"},
            {"label": "Adam Beta2:", "var": self.adam_beta2_var, "width": 12, "help": "AdamW beta2"},
            {"label": "Adam Epsilon:", "var": self.adam_epsilon_var, "width": 12, "help": "AdamW epsilon"},
            {"label": "Grad Accumulation:", "var": self.gradient_accumulation_steps_var, "width": 12, "help": "Gradient accumulation steps", "type": "combo", "values": [1, 2, 4, 8, 16]},
            {"label": "Max Grad Norm:", "var": self.max_grad_norm_var, "width": 12, "help": "Gradient clipping"},
        ]

        dataset_fields = [
            {"label": "Resolution:", "var": self.resolution_var, "width": 12, "help": "Training image resolution", "type": "combo", "values": [256, 384, 512, 640, 768, 1024]},
            {"label": "Caption Prefix:", "var": self.caption_prefix_var, "width": 40, "help": "Default prompt prefix"},
            {"label": "Validation Samples:", "var": self.validation_samples_to_check_var, "width": 12, "help": "Dataset token validation sample count"},
        ]

        precision_fields = [
            {"label": "Mixed Precision:", "var": self.mixed_precision_var, "width": 12, "help": "Precision mode", "type": "combo", "values": ["no", "fp16", "bf16"]},
        ]

        logging_fields = [
            {"label": "Logging Steps:", "var": self.logging_steps_var, "width": 12, "help": "How often to log"},
            {"label": "Save Steps:", "var": self.save_steps_var, "width": 12, "help": "How often to save embeddings"},
            {"label": "Preview Steps:", "var": self.preview_steps_var, "width": 12, "help": "How often to generate preview"},
            {"label": "Preview Prompt:", "var": self.preview_prompt_var, "width": 40, "help": "Optional custom preview prompt"},
            {"label": "Preview Inference Steps:", "var": self.preview_inference_steps_var, "width": 12, "help": "Preview generation steps", "type": "combo", "values": [10, 20, 30, 50]},
            {"label": "Preview Guidance Scale:", "var": self.preview_guidance_scale_var, "width": 12, "help": "Preview CFG scale"},
        ]

        early_stop_fields = [
            {"label": "Early Stop Patience:", "var": self.early_stopping_patience_var, "width": 12, "help": "0 disables early stopping"},
            {"label": "Early Stop Min Delta:", "var": self.early_stopping_min_delta_var, "width": 12, "help": "Minimum loss improvement required"},
        ]

        sections = [
            ("Paths / Model", paths_fields),
            ("Training Core", training_fields),
            ("Optimizer", optimizer_fields),
            ("Image / Dataset Processing", dataset_fields),
            ("Precision", precision_fields),
            ("Logging / Saving / Preview", logging_fields),
            ("Early Stopping", early_stop_fields),
        ]

        row_index = 1
        for section_title, section_fields in sections:
            frame = ttk.LabelFrame(self.main_frame, text=section_title, padding="10")
            frame.grid(row=row_index, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

            for i, field in enumerate(section_fields):
                widgets = self._add_field(frame, i, field)
                self._dynamic_widgets[field["label"]] = widgets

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

        if self._matplotlib_available:
            preview_frame = ttk.LabelFrame(self.main_frame, text="Projected Learning Rate Preview", padding="10")
            preview_frame.grid(row=row_index + 1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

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

            row_index += 1
        else:
            preview_frame = ttk.LabelFrame(self.main_frame, text="Projected Learning Rate Preview", padding="10")
            preview_frame.grid(row=row_index + 1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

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

            row_index += 1

        row_index += 1

        # extra buttons
        tools_frame = ttk.LabelFrame(self.main_frame, text="Utilities", padding="10")
        tools_frame.grid(row=row_index, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        ttk.Button(tools_frame, text="Select Local Model Folder", command=self.select_pretrained_model_dir).grid(
            row=0, column=0, sticky=tk.W, pady=4, padx=5
        )
        ttk.Button(tools_frame, text="Set Workers to CPU Cores", command=self.set_workers_to_cpu).grid(
            row=0, column=1, sticky=tk.W, pady=4, padx=5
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

        row_index += 1
        self.button_frame_row = row_index
        self._setup_bottom_controls()

        self.lr_scheduler_var.trace_add("write", self._update_lr_scheduler_visibility)
        self._update_lr_scheduler_visibility()

    def set_workers_to_cpu(self):
        cpu_count = os.cpu_count() or 2
        self.num_workers_var.set(cpu_count)

    def select_output_dir(self):
        folder_selected = filedialog.askdirectory(title="Select Output Directory")
        if folder_selected:
            self.output_dir_var.set(folder_selected)

    def select_pretrained_model_dir(self):
        folder_selected = filedialog.askdirectory(title="Select Local Pretrained Model Folder")
        if folder_selected:
            self.pretrained_model_var.set(folder_selected)

    def select_dataset_folder(self):
        folder_selected = filedialog.askdirectory(title="Select Dataset Folder")
        if folder_selected:
            self.dataset_folder_var.set(folder_selected)
        self._schedule_lr_preview_update()

    def show_help_window(self):
        import tkinter.font as tkfont
        try:
            from .markdown_formatter import SimpleMarkdownText
        except ImportError:
            from markdown_formatter import SimpleMarkdownText

        help_win = tk.Toplevel(self.root)
        help_win.title("Help / FAQ")
        help_win.geometry("900x1250")
        help_win.resizable(True, True)

        default_font = tkfont.nametofont("TkDefaultFont")
        text = SimpleMarkdownText(help_win, wrap=tk.WORD, font=default_font)
        text.pack(expand=True, fill=tk.BOTH, padx=10, pady=10)

        md_path = os.path.join(os.path.dirname(__file__), "../../docs/help_faq_train_textual_inversion.md")
        try:
            with open(md_path, "r", encoding="utf-8") as f:
                help_content = f.read()
        except Exception as e:
            help_content = f"Help content could not be loaded.\n\nError: {e}"

        text.insert_markdown(help_content)
        text.config(state="disabled")
        ttk.Button(help_win, text="Close", command=help_win.destroy).pack(pady=10)

    def stop_training(self):
        if self._current_runner and self._current_runner.is_running():
            self._current_runner.stop()
            self.start_button.config(state=tk.DISABLED)
            self._poll_runner_finished()

    def run_all(self):
        from tkinter.scrolledtext import ScrolledText

        if self._current_runner and self._current_runner.is_running():
            messagebox.showwarning("Training Running", "A training job is already running.")
            return

        try:
            from src.logic.step5_train_textual_inversion import TextualInversionTrainer
        except ImportError:
            messagebox.showerror("Import Error", "Could not import TextualInversionTrainer.")
            return

        try:
            from src.logic.training_runner import TrainingRunner
        except ImportError:
            messagebox.showerror("Import Error", "Could not import TrainingRunner.")
            return

        try:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        except ImportError:
            messagebox.showerror("Missing Dependency", "matplotlib is required for real-time loss graph.")
            return

        try:
            args = self._build_args()
        except ValueError as e:
            messagebox.showerror("Invalid LR Input", f"Could not parse one or more LR values.\n\nError: {e}")
            return

        if not args.dataset_dir or not os.path.isdir(args.dataset_dir):
            messagebox.showerror("Invalid Dataset", "Please select a valid dataset folder.")
            return

        if not args.placeholder_token:
            messagebox.showerror("Missing Placeholder Token", "Placeholder token is required.")
            return

        if not args.pretrained_model_name_or_path:
            messagebox.showerror("Missing Model", "Pretrained model path or HF id is required.")
            return

        # For epoch-based mode, allow max_train_steps <= 0 as long as epochs > 0
        if args.max_train_steps <= 0 and args.num_train_epochs <= 0:
            messagebox.showerror(
                "Missing Training Length",
                "Set Max Train Steps > 0, or set Num Train Epochs > 0."
            )
            return

        log_window = tk.Toplevel(self.root)
        log_window.title("Training Log")
        log_window.geometry("1000x900")

        main_vframe = ttk.Frame(log_window)
        main_vframe.pack(fill=tk.BOTH, expand=True)

        status_var = tk.StringVar(value="Idle")
        status_label = ttk.Label(main_vframe, textvariable=status_var, font=("Arial", 12, "italic"))
        status_label.pack(pady=5)

        progress_frame = ttk.Frame(main_vframe)
        progress_frame.pack(fill=tk.X, padx=10, pady=5)

        initial_max_steps = args.max_train_steps if args.max_train_steps > 0 else max(args.num_train_epochs, 1)

        progress_label = ttk.Label(progress_frame, text=f"Progress: Step 0/{initial_max_steps}")
        progress_label.pack(side=tk.LEFT)

        progress_var = tk.DoubleVar(value=0)
        progress_bar = ttk.Progressbar(
            progress_frame,
            variable=progress_var,
            maximum=initial_max_steps,
            length=400
        )
        progress_bar.pack(side=tk.LEFT, padx=10, fill=tk.X, expand=True)

        # ----- Loss graph -----
        graph_frame = ttk.LabelFrame(main_vframe, text="Real-Time Loss", padding=5)
        graph_frame.pack(fill=tk.BOTH, expand=False, padx=10, pady=5)

        fig = Figure(figsize=(8, 3), dpi=100)
        ax = fig.add_subplot(111)
        ax.set_title("Training Loss")
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)

        loss_steps = []
        loss_values = []
        (loss_line,) = ax.plot([], [], color="blue", linewidth=1.5)

        canvas = FigureCanvasTkAgg(fig, master=graph_frame)
        canvas_widget = canvas.get_tk_widget()
        canvas_widget.pack(fill=tk.BOTH, expand=True)
        canvas.draw()
        # ----------------------

        log_text = ScrolledText(main_vframe, width=100, height=20, font=("Consolas", 10))
        log_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        log_text.tag_config("info", foreground="blue")
        log_text.tag_config("warning", foreground="orange")
        log_text.tag_config("error", foreground="red")

        clear_btn = ttk.Button(main_vframe, text="Clear Log", command=lambda: log_text.delete("1.0", tk.END))
        clear_btn.pack(pady=5)

        image_frame = ttk.Frame(log_window)
        image_frame.pack(fill=tk.BOTH, padx=10, pady=5)

        image_label = ttk.Label(image_frame, text="Sample Output:")
        image_label.pack(anchor=tk.W)

        preview_img_label = ttk.Label(image_frame)
        preview_img_label.pack()

        self._current_log_window = log_window
        self.start_button.config(state=tk.DISABLED)

        def safe_after(fn, *a, **kw):
            if log_window.winfo_exists():
                log_window.after(0, lambda: fn(*a, **kw))

        def on_status(msg):
            safe_after(status_var.set, msg)

        def on_progress(step, max_steps):
            def update():
                percent = (step / max_steps) * 100 if max_steps else 0
                progress_label.config(text=f"Progress: Step {step}/{max_steps} ({percent:.1f}%)")
                progress_bar.configure(maximum=max_steps)
                progress_var.set(step)
            safe_after(update)

        def on_log(msg, level):
            def write():
                tag = level if level in ("info", "warning", "error") else None
                log_text.insert(tk.END, msg + "\n", tag)
                log_text.see(tk.END)
            safe_after(write)

        def on_loss(step, loss):
            def update():
                loss_steps.append(step)
                loss_values.append(loss)
                loss_line.set_data(loss_steps, loss_values)
                ax.relim()
                ax.autoscale_view()
                canvas.draw_idle()
            safe_after(update)

        def on_image(image, step):
            from PIL import ImageTk

            def update():
                img_tk = ImageTk.PhotoImage(image)
                preview_img_label.img_tk = img_tk
                preview_img_label.config(image=img_tk)
            safe_after(update)

        def on_complete():
            def update():
                status_var.set("Training Complete.")
                self.start_button.config(state=tk.NORMAL)
                self._current_runner = None
            safe_after(update)

        def on_error(trace):
            def update():
                log_text.insert(tk.END, f"\nError during training:\n{trace}\n", "error")
                log_text.see(tk.END)
                status_var.set("Error")
                self.start_button.config(state=tk.NORMAL)
                self._current_runner = None
            safe_after(update)

        callbacks = {
            "on_status": on_status,
            "on_progress": on_progress,
            "on_log": on_log,
            "on_loss": on_loss,
            "on_image": on_image,
            "on_complete": on_complete,
            "on_error": on_error,
        }

        def on_log_window_close():
            if self._current_runner and self._current_runner.is_running():
                if messagebox.askyesno("Stop Training?", "Training is still running. Stop it and close this window?"):
                    self._current_runner.stop()
                else:
                    return
            try:
                log_window.destroy()
            except Exception:
                pass
            self._current_log_window = None
            self.start_button.config(state=tk.NORMAL)

        log_window.protocol("WM_DELETE_WINDOW", on_log_window_close)

        self._current_runner = TrainingRunner(TextualInversionTrainer, args, callbacks)
        self._current_runner.run()

    def reset_all(self):
        self.dataset_folder_var.set("")
        self.output_dir_var.set("output_embedding")
        self.pretrained_model_var.set("runwayml/stable-diffusion-v1-5")
        self.placeholder_token_var.set("")
        self.initializer_token_var.set("")

        self.learning_rate_var.set(5e-4)
        self.train_batch_size_var.set(4)
        self.max_train_steps_var.set(1000)
        self.num_train_epochs_var.set(0)
        self.early_stopping_patience_var.set(0)
        self.early_stopping_min_delta_var.set(0.0)
        self.seed_var.set(42)
        self.num_workers_var.set(2)

        self.weight_decay_var.set(1e-2)
        self.adam_beta1_var.set(0.9)
        self.adam_beta2_var.set(0.999)
        self.adam_epsilon_var.set(1e-8)

        self.gradient_accumulation_steps_var.set(1)
        self.max_grad_norm_var.set(1.0)

        self.resolution_var.set(512)
        self.center_crop_var.set(False)
        self.disable_placeholder_injection_var.set(False)
        self.caption_prefix_var.set("a photo of")
        self.repeats_var.set(100)

        self.mixed_precision_var.set("fp16")

        self.lr_scheduler_var.set("constant_with_warmup")
        self.lr_warmup_steps_var.set(100)
        self.lr_num_cycles_var.set(1)

        self._lr_sync_guard = True
        try:
            self.lr_start_var.set("0.0005")
            self.lr_end_var.set("0.0005")
            self.lr_warmup_start_var.set("0.0")

            self.lr_start_factor_var.set("1.0")
            self.lr_end_factor_var.set("1.0")
            self.lr_warmup_start_factor_var.set("0.0")
        finally:
            self._lr_sync_guard = False

        self.lr_polynomial_power_var.set(1.0)

        self.logging_steps_var.set(10)
        self.save_steps_var.set(200)
        self.preview_steps_var.set(100)

        self.preview_prompt_var.set("")
        self.preview_inference_steps_var.set(20)
        self.preview_guidance_scale_var.set(7.5)

        self.validation_samples_to_check_var.set(32)

        self.enable_attention_slicing_var.set(True)
        self.enable_vae_slicing_var.set(False)
        self.enable_vae_tiling_var.set(False)
        self.enable_xformers_var.set(False)

        self._with_lr_sync_guard(self._sync_all_abs_from_base_and_factors)
        self._update_lr_scheduler_visibility()
        self._schedule_lr_preview_update()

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
