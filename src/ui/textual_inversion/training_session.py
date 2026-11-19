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
    model_family = getattr(args, "model_family", "sd15")

    trainers = {
        "sdxl": ("src.logic.textual_inversion.sdxl", "SDXLTextualInversionTrainer"),
        "sd15": ("src.logic.textual_inversion.sd15", "SD15TextualInversionTrainer"),
    }

    module_name, class_name = trainers.get(model_family, trainers["sd15"])

    try:
        module = __import__(module_name, fromlist=[class_name])
        return getattr(module, class_name)
    except ImportError as e:
        raise ImportError(f"Could not import trainer for '{model_family}': {e}")


def _validate_args(args):
    checks = [
        (
            args.dataset_dir and os.path.isdir(args.dataset_dir),
            "Invalid Dataset",
            "Please select a valid dataset folder.",
        ),
        (
            bool(args.placeholder_token),
            "Missing Placeholder Token",
            "Placeholder token is required.",
        ),
        (
            bool(args.pretrained_model_name_or_path),
            "Missing Model",
            "Pretrained model path or HF id is required.",
        ),
        (
            args.max_train_steps > 0 or (args.num_train_epochs is not None and args.num_train_epochs > 0),
            "Missing Training Length",
            "Set Max Train Steps > 0, or set Num Train Epochs > 0.",
        ),
    ]

    for ok, title, msg in checks:
        if not ok:
            messagebox.showerror(title, msg)
            return False
    return True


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

    if not _validate_args(args):
        return

    log_window = tk.Toplevel(ui.root)
    log_window.title("Training Log")
    log_window.geometry("1050x1200")

    main_vframe = ttk.Frame(log_window)
    main_vframe.pack(fill=tk.BOTH, expand=True)

    status_var = tk.StringVar(value="Idle")
    status_label = ttk.Label(main_vframe, textvariable=status_var, font=("Arial", 12, "italic"))
    status_label.pack(pady=5)

    progress_frame = ttk.Frame(main_vframe)
    progress_frame.pack(fill=tk.X, padx=10, pady=5)

    initial_max_steps = (
        args.max_train_steps
        if args.max_train_steps and args.max_train_steps > 0
        else max(getattr(args, "num_train_epochs", 1) or 1, 1)
    )

    progress_label = ttk.Label(progress_frame, text=f"Progress: Step 0/{initial_max_steps}")
    progress_label.pack(side=tk.LEFT)

    progress_var = tk.DoubleVar(value=0)
    progress_bar = ttk.Progressbar(
        progress_frame,
        variable=progress_var,
        maximum=initial_max_steps,
        length=400,
    )
    progress_bar.pack(side=tk.LEFT, padx=10, fill=tk.X, expand=True)

    graph_frame = ttk.LabelFrame(main_vframe, text="Real-Time Smoothed Loss", padding=5)
    graph_frame.pack(fill=tk.BOTH, expand=False, padx=10, pady=5)

    fig = Figure(figsize=(8, 3), dpi=100)
    ax = fig.add_subplot(111)
    ax.set_title("Training Loss (EMA Smoothed)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)

    loss_steps = []
    loss_values = []
    (loss_line,) = ax.plot([], [], color="blue", linewidth=1.5, label="EMA Loss")
    ax.legend(loc="upper right")

    canvas = FigureCanvasTkAgg(fig, master=graph_frame)
    canvas_widget = canvas.get_tk_widget()
    canvas_widget.pack(fill=tk.BOTH, expand=True)
    canvas.draw()

    log_text = ScrolledText(main_vframe, width=100, height=18, font=("Consolas", 10))
    log_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
    log_text.tag_config("info", foreground="blue")
    log_text.tag_config("warning", foreground="orange")
    log_text.tag_config("error", foreground="red")

    btn_frame = ttk.Frame(main_vframe)
    btn_frame.pack(fill=tk.X, padx=5, pady=5)

    def save_loss_plot():
        from tkinter import filedialog
        default_name = "training_loss.png"
        out_dir = getattr(args, "output_dir", ".")
        init_file = os.path.join(out_dir, default_name) if os.path.isdir(out_dir) else default_name
        dest = filedialog.asksaveasfilename(
            title="Save Loss Curve",
            initialfile=os.path.basename(init_file),
            initialdir=os.path.dirname(init_file) if os.path.isdir(out_dir) else ".",
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("All Files", "*.*")],
        )
        if dest:
            try:
                fig.savefig(dest, dpi=150, bbox_inches="tight")
                messagebox.showinfo("Saved", f"Loss plot saved to:\n{dest}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save plot:\n{e}")

    def open_output_folder():
        from src.logic.system_info import open_folder_in_file_manager
        out_dir = getattr(args, "output_dir", ".")
        if not os.path.exists(out_dir):
            messagebox.showinfo("Information", "Output folder does not exist yet.")
            return
        open_folder_in_file_manager(out_dir)

    ttk.Button(btn_frame, text="📊 Save Loss Plot", command=save_loss_plot).pack(side=tk.LEFT, padx=4)
    ttk.Button(btn_frame, text="📁 Open Output Folder", command=open_output_folder).pack(side=tk.LEFT, padx=4)
    ttk.Button(btn_frame, text="Clear Log", command=lambda: log_text.delete("1.0", tk.END)).pack(side=tk.LEFT, padx=4)

    image_frame = ttk.Frame(log_window)
    image_frame.pack(fill=tk.BOTH, padx=10, pady=5)

    image_label = ttk.Label(image_frame, text="Sample Output:")
    image_label.pack(anchor=tk.W)

    preview_img_label = ttk.Label(image_frame)
    preview_img_label.pack()

    ui._current_log_window = log_window
    ui.start_button.config(state=tk.DISABLED)

    def safe_after(fn, *a, **kw):
        def execute():
            try:
                if log_window.winfo_exists():
                    fn(*a, **kw)
            except (tk.TclError, RuntimeError):
                pass

        try:
            if ui.root.winfo_exists():
                ui.root.after(0, execute)
        except (tk.TclError, RuntimeError):
            pass


    import time
    start_time = [None]
    last_plot_time = [0.0]

    def reset_runner_state():
        ui.start_button.config(state=tk.NORMAL)
        ui._current_runner = None

    def on_status(msg):
        safe_after(status_var.set, msg)

    def on_progress(step, max_steps):
        if start_time[0] is None and step > 0:
            start_time[0] = time.time()

        def update():
            percent = (step / max_steps) * 100 if max_steps else 0
            speed_str = ""
            eta_str = ""
            if start_time[0] is not None and step > 2:
                elapsed = time.time() - start_time[0]
                if elapsed > 0.5:
                    speed = step / elapsed
                    if speed >= 1.0:
                        speed_str = f" | {speed:.1f} it/s"
                    else:
                        speed_str = f" | {1.0 / speed:.1f} s/it"

                    remaining_steps = max(0, max_steps - step)
                    remaining_sec = int(remaining_steps / speed)
                    hrs, rem = divmod(remaining_sec, 3600)
                    mins, secs = divmod(rem, 60)
                    if hrs > 0:
                        eta_str = f" | ETA: {hrs:02d}:{mins:02d}:{secs:02d}"
                    else:
                        eta_str = f" | ETA: {mins:02d}:{secs:02d}"

            progress_label.config(text=f"Progress: Step {step}/{max_steps} ({percent:.1f}%){speed_str}{eta_str}")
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
        loss_steps.append(step)
        loss_values.append(loss)

        now = time.time()
        # Throttle plot redraws to at most 4Hz (every 250ms) to eliminate GUI lag during rapid training
        if (now - last_plot_time[0] >= 0.25) or (step == 1):
            last_plot_time[0] = now

            def update():
                loss_line.set_data(loss_steps, loss_values)
                ax.relim()
                ax.autoscale_view()
                canvas.draw_idle()

            safe_after(update)

    def on_raw_loss(step, loss):
        # Optional callback; currently not plotted to avoid noisy graph
        pass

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
            out_dir = getattr(args, "output_dir", ".")
            if os.path.isdir(out_dir):
                auto_plot_path = os.path.join(out_dir, "loss_curve.png")
                try:
                    fig.savefig(auto_plot_path, dpi=150, bbox_inches="tight")
                    log_text.insert(tk.END, f"\n✓ Auto-saved loss curve to: {auto_plot_path}\n", "info")
                except Exception:
                    pass
            log_text.insert(tk.END, f"\n🎉 Training complete! Check outputs in: {out_dir}\n", "info")
            log_text.see(tk.END)
            reset_runner_state()

        safe_after(update)

    def on_error(trace):
        def update():
            log_text.insert(tk.END, f"\nError during training:\n{trace}\n", "error")
            log_text.see(tk.END)
            status_var.set("Error")
            reset_runner_state()

        safe_after(update)

    callbacks = {
        "on_status": on_status,
        "on_progress": on_progress,
        "on_log": on_log,
        "on_loss": on_loss,
        "on_raw_loss": on_raw_loss,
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
