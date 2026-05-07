import math
import os


def init_plotting(ui):
    ui._matplotlib_available = False
    ui.Figure = None
    ui.FigureCanvasTkAgg = None
    try:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        ui.Figure = Figure
        ui.FigureCanvasTkAgg = FigureCanvasTkAgg
        ui._matplotlib_available = True
    except Exception:
        ui._matplotlib_available = False


def format_float(value):
    try:
        return f"{float(value):.10g}"
    except Exception:
        return str(value)


def parse_optional_float(value: str):
    value = (value or "").strip()
    if value == "":
        return None
    return float(value)


def parse_required_float(value: str):
    value = (value or "").strip()
    if value == "":
        raise ValueError("Value cannot be blank.")
    return float(value)


def sync_abs_from_factor(ui, abs_var, factor_var):
    base_lr = ui.learning_rate_var.get()
    if base_lr <= 0:
        return
    factor_text = factor_var.get().strip()
    if factor_text == "":
        return
    factor = float(factor_text)
    abs_var.set(format_float(base_lr * factor))


def sync_factor_from_abs(ui, abs_var, factor_var):
    base_lr = ui.learning_rate_var.get()
    if base_lr <= 0:
        return
    abs_text = abs_var.get().strip()
    if abs_text == "":
        return
    abs_value = float(abs_text)
    factor_var.set(format_float(abs_value / base_lr))


def sync_all_abs_from_base_and_factors(ui):
    sync_abs_from_factor(ui, ui.lr_start_var, ui.lr_start_factor_var)
    sync_abs_from_factor(ui, ui.lr_end_var, ui.lr_end_factor_var)
    sync_abs_from_factor(ui, ui.lr_warmup_start_var, ui.lr_warmup_start_factor_var)


def with_lr_sync_guard(ui, fn):
    if ui._lr_sync_guard:
        return
    ui._lr_sync_guard = True
    try:
        fn()
    except Exception:
        pass
    finally:
        ui._lr_sync_guard = False


def setup_lr_sync(ui):
    def on_learning_rate_changed(*_):
        with_lr_sync_guard(ui, lambda: sync_all_abs_from_base_and_factors(ui))
        schedule_lr_preview_update(ui)

    def on_lr_start_abs_changed(*_):
        with_lr_sync_guard(ui, lambda: sync_factor_from_abs(ui, ui.lr_start_var, ui.lr_start_factor_var))
        schedule_lr_preview_update(ui)

    def on_lr_start_factor_changed(*_):
        with_lr_sync_guard(ui, lambda: sync_abs_from_factor(ui, ui.lr_start_var, ui.lr_start_factor_var))
        schedule_lr_preview_update(ui)

    def on_lr_end_abs_changed(*_):
        with_lr_sync_guard(ui, lambda: sync_factor_from_abs(ui, ui.lr_end_var, ui.lr_end_factor_var))
        schedule_lr_preview_update(ui)

    def on_lr_end_factor_changed(*_):
        with_lr_sync_guard(ui, lambda: sync_abs_from_factor(ui, ui.lr_end_var, ui.lr_end_factor_var))
        schedule_lr_preview_update(ui)

    def on_lr_warmup_start_abs_changed(*_):
        with_lr_sync_guard(
            ui,
            lambda: sync_factor_from_abs(ui, ui.lr_warmup_start_var, ui.lr_warmup_start_factor_var),
        )
        schedule_lr_preview_update(ui)

    def on_lr_warmup_start_factor_changed(*_):
        with_lr_sync_guard(
            ui,
            lambda: sync_abs_from_factor(ui, ui.lr_warmup_start_var, ui.lr_warmup_start_factor_var),
        )
        schedule_lr_preview_update(ui)

    ui.learning_rate_var.trace_add("write", on_learning_rate_changed)
    ui.lr_start_var.trace_add("write", on_lr_start_abs_changed)
    ui.lr_start_factor_var.trace_add("write", on_lr_start_factor_changed)
    ui.lr_end_var.trace_add("write", on_lr_end_abs_changed)
    ui.lr_end_factor_var.trace_add("write", on_lr_end_factor_changed)
    ui.lr_warmup_start_var.trace_add("write", on_lr_warmup_start_abs_changed)
    ui.lr_warmup_start_factor_var.trace_add("write", on_lr_warmup_start_factor_changed)

    sync_all_abs_from_base_and_factors(ui)


def setup_lr_preview_traces(ui):
    traced_vars = [
        ui.learning_rate_var,
        ui.lr_scheduler_var,
        ui.lr_warmup_steps_var,
        ui.lr_num_cycles_var,
        ui.lr_start_var,
        ui.lr_end_var,
        ui.lr_warmup_start_var,
        ui.lr_start_factor_var,
        ui.lr_end_factor_var,
        ui.lr_warmup_start_factor_var,
        ui.lr_polynomial_power_var,
        ui.max_train_steps_var,
        ui.num_train_epochs_var,
        ui.train_batch_size_var,
        ui.gradient_accumulation_steps_var,
        ui.repeats_var,
    ]
    for var in traced_vars:
        var.trace_add("write", lambda *_: schedule_lr_preview_update(ui))


def schedule_lr_preview_update(ui):
    if ui._lr_preview_after_id is not None:
        try:
            ui.root.after_cancel(ui._lr_preview_after_id)
        except Exception:
            pass
    ui._lr_preview_after_id = ui.root.after(120, lambda: update_lr_preview(ui))


def estimate_total_steps_for_preview(ui):
    max_steps = ui.max_train_steps_var.get()
    if max_steps and max_steps > 0:
        return max_steps

    epochs = ui.num_train_epochs_var.get()
    if epochs and epochs > 0:
        batch_size = max(1, ui.train_batch_size_var.get())
        grad_accum = max(1, ui.gradient_accumulation_steps_var.get())
        repeats = max(1, ui.repeats_var.get())

        dataset_dir = ui.dataset_folder_var.get().strip()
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


def resolve_preview_lr_config(ui):
    base_lr = float(ui.learning_rate_var.get())
    if base_lr <= 0:
        raise ValueError("Learning Rate must be > 0")

    lr_start = parse_optional_float(ui.lr_start_var.get())
    lr_end = parse_optional_float(ui.lr_end_var.get())
    lr_warmup_start = parse_optional_float(ui.lr_warmup_start_var.get())

    lr_start_factor = parse_required_float(ui.lr_start_factor_var.get())
    lr_end_factor = parse_required_float(ui.lr_end_factor_var.get())
    lr_warmup_start_factor = parse_required_float(ui.lr_warmup_start_factor_var.get())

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


def interpolate_lr_factor(start, end, progress, mode, power=1.0):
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


def compute_lr_curve(total_steps, scheduler_name, warmup_steps, num_cycles, start_factor, end_factor, warmup_start_factor, polynomial_power):
    lrs = []
    for step in range(total_steps):
        if warmup_steps > 0 and step < warmup_steps:
            warmup_progress = float(step) / float(max(1, warmup_steps))
            factor = interpolate_lr_factor(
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
                factor = interpolate_lr_factor(start_factor, end_factor, progress, mode="linear")
            elif scheduler_name == "cosine":
                factor = interpolate_lr_factor(start_factor, end_factor, progress, mode="cosine")
            elif scheduler_name == "cosine_with_restarts":
                if progress >= 1.0:
                    factor = end_factor
                else:
                    cycle_progress = (progress * num_cycles) % 1.0
                    factor = interpolate_lr_factor(start_factor, end_factor, cycle_progress, mode="cosine")
            elif scheduler_name == "polynomial":
                factor = interpolate_lr_factor(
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


def update_lr_preview_summary(ui, text, color=None):
    label = ui._lr_preview_widgets.get("summary_label")
    if label is None:
        return
    label.config(text=text)
    label.config(foreground=color or "black")


def update_lr_preview(ui):
    ui._lr_preview_after_id = None

    if not ui._matplotlib_available:
        update_lr_preview_summary(
            ui,
            "matplotlib is not installed, so LR preview graph is unavailable.",
            color="red",
        )
        return

    try:
        total_steps = estimate_total_steps_for_preview(ui)
        warmup_steps = max(0, int(ui.lr_warmup_steps_var.get()))
        num_cycles = max(1, int(ui.lr_num_cycles_var.get()))
        polynomial_power = float(ui.lr_polynomial_power_var.get())
        scheduler_name = ui.lr_scheduler_var.get().strip()

        lr_config = resolve_preview_lr_config(ui)

        factors = compute_lr_curve(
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

        ax = ui._lr_preview_widgets.get("ax")
        line = ui._lr_preview_widgets.get("line")
        canvas = ui._lr_preview_widgets.get("canvas")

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
        update_lr_preview_summary(ui, summary)

    except Exception as e:
        ax = ui._lr_preview_widgets.get("ax")
        canvas = ui._lr_preview_widgets.get("canvas")
        line = ui._lr_preview_widgets.get("line")
        if ax is not None and line is not None and canvas is not None:
            line.set_data([], [])
            ax.cla()
            ax.set_title("Projected Actual Learning Rate")
            ax.set_xlabel("Step")
            ax.set_ylabel("Learning Rate")
            ax.grid(True, alpha=0.3)
            canvas.draw_idle()

        update_lr_preview_summary(ui, f"LR preview unavailable: {e}", color="red")


def set_widget_visibility(ui, field_label, show):
    widgets = ui._dynamic_widgets.get(field_label)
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


def update_lr_scheduler_visibility(ui, *_args):
    scheduler = ui.lr_scheduler_var.get().strip()
    set_widget_visibility(ui, "LR Num Cycles:", scheduler == "cosine_with_restarts")
    set_widget_visibility(ui, "LR Polynomial Power:", scheduler == "polynomial")
    schedule_lr_preview_update(ui)
