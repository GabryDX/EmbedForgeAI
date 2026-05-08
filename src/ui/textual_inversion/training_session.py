import os
import tkinter as tk
from tkinter import ttk, messagebox


def poll_runner_finished(ui):
    if ui._current_runner and ui._current_runner.is_running():
        ui.root.after(200, lambda: poll_runner_finished(ui))
    else:
        ui.start_button.config(state=tk.NORMAL)


def stop_training(ui):
    if ui._current_runner and ui._current_runner.is_running():
        ui._current_runner.stop()
        ui.start_button.config(state=tk.DISABLED)
        poll_runner_finished(ui)


def _resolve_trainer_class(args):
    """
    Return the correct trainer class based on args.model_family.
    """
    model_family = getattr(args, "model_family", None)

    if model_family == "sdxl":
        try:
            from src.logic.textual_inversion.sdxl import SDXLTextualInversionTrainer
            return SDXLTextualInversionTrainer
        except ImportError as e:
            raise ImportError(f"Could not import SDXL trainer: {e}")

    # default to sd15 if not explicitly sdxl
    try:
        from src.logic.textual_inversion.sd15 import SD15TextualInversionTrainer
        return SD15TextualInversionTrainer
    except ImportError as e:
        raise ImportError(f"Could not import SD1.5 trainer: {e}")


def run_all(ui):
    from tkinter.scrolledtext import ScrolledText

    if ui._current_runner and ui._current_runner.is_running():
        messagebox.showwarning("Training Running", "A training job is already running.")
        return

    try:
        from src.logic.textual_inversion.training_runner import TrainingRunner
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
        args = ui._build_args()
    except ValueError as e:
        messagebox.showerror("Invalid LR Input", f"Could not parse one or more LR values.\n\nError: {e}")
        return

    try:
        TrainerClass = _resolve_trainer_class(args)
    except ImportError as e:
        messagebox.showerror("Import Error", str(e))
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

    if args.max_train_steps <= 0 and (args.num_train_epochs is None or args.num_train_epochs <= 0):
        messagebox.showerror(
            "Missing Training Length",
            "Set Max Train Steps > 0, or set Num Train Epochs > 0."
        )
        return

    log_window = tk.Toplevel(ui.root)
    log_window.title("Training Log")
    log_window.geometry("1000x900")

    main_vframe = ttk.Frame(log_window)
    main_vframe.pack(fill=tk.BOTH, expand=True)

    status_var = tk.StringVar(value="Idle")
    status_label = ttk.Label(main_vframe, textvariable=status_var, font=("Arial", 12, "italic"))
    status_label.pack(pady=5)

    progress_frame = ttk.Frame(main_vframe)
    progress_frame.pack(fill=tk.X, padx=10, pady=5)

    initial_max_steps = args.max_train_steps if args.max_train_steps and args.max_train_steps > 0 else max(getattr(args, "num_train_epochs", 1) or 1, 1)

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

    ui._current_log_window = log_window
    ui.start_button.config(state=tk.DISABLED)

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
            ui.start_button.config(state=tk.NORMAL)
            ui._current_runner = None
        safe_after(update)

    def on_error(trace):
        def update():
            log_text.insert(tk.END, f"\nError during training:\n{trace}\n", "error")
            log_text.see(tk.END)
            status_var.set("Error")
            ui.start_button.config(state=tk.NORMAL)
            ui._current_runner = None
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
        if ui._current_runner and ui._current_runner.is_running():
            if messagebox.askyesno("Stop Training?", "Training is still running. Stop it and close this window?"):
                ui._current_runner.stop()
            else:
                return
        try:
            log_window.destroy()
        except Exception:
            pass
        ui._current_log_window = None
        ui.start_button.config(state=tk.NORMAL)

    log_window.protocol("WM_DELETE_WINDOW", on_log_window_close)

    ui._current_runner = TrainingRunner(TrainerClass, args, callbacks)
    ui._current_runner.run()
