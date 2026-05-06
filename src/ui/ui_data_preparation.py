import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from src.logic.data_preparation import DataPreparationPipeline


class TextualInversionDataPreparationUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Stable Diffusion Textual Inversion Data Preparation")
        # Remove fixed geometry, allow window to resize based on content
        self.root.resizable(True, True)
        self.setup_ui()

    def setup_ui(self):
        # Main frame
        self.main_frame = ttk.Frame(self.root, padding="10")
        self.main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Title
        ttk.Label(
            self.main_frame,
            text="Textual Inversion Data Preparation",
            font=("Arial", 14, "bold")
        ).grid(row=0, column=0, columnspan=2, pady=10)

        # Step 1: Setup
        self._setup_step1()
        # Step 2: Square Padding
        self._setup_step2()
        # Step 3: Face and Body Identification
        self._setup_step3()
        # Step 4: Normalization
        self._setup_step4()
        # Step 5: Caption Generation
        self._setup_step5()
        # Bottom controls
        self._setup_bottom_controls()

    def _setup_step1(self):
        setup_frame = ttk.LabelFrame(self.main_frame, text="Step 1: Setup", padding="10")
        setup_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        # Entry for dataset folder path
        self.dataset_folder_var = tk.StringVar()
        self.dataset_folder_entry = ttk.Entry(
            setup_frame,
            textvariable=self.dataset_folder_var,
            width=50
        )
        self.dataset_folder_entry.pack(side=tk.LEFT, padx=(0, 10), fill=tk.X, expand=True)

        # Button to select folder
        ttk.Button(
            setup_frame,
            text="Select Dataset Folder",
            command=self.select_dataset_folder
        ).pack(side=tk.LEFT, padx=(0, 5))

        self.dataset_folder = None

    def _setup_step2(self):
        self.square_padding_var = tk.BooleanVar(value=True)
        step2_frame = ttk.LabelFrame(self.main_frame, text="Step 2: Square Padding", padding="10")
        step2_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        # Use grid for alignment
        cb = ttk.Checkbutton(
            step2_frame,
            text="Enable Square Padding",
            variable=self.square_padding_var
        )
        cb.grid(row=0, column=0, sticky=tk.W, padx=5)

        self.status_step_2 = ttk.Label(step2_frame)
        self.status_step_2.grid(row=0, column=2, sticky=tk.E, padx=10)

        # Only last column stretches, so others stay left-aligned
        step2_frame.grid_columnconfigure(1, weight=1)

        def update_status(*_):
            enabled = self.square_padding_var.get()
            self.status_step_2.config(
                text="✓ Enabled" if enabled else "⏸ Disabled",
                foreground="green" if enabled else "gray"
            )

        self.square_padding_var.trace_add('write', lambda *_: update_status())
        update_status()

    def _setup_step3(self):
        self.face_body_enabled_var = tk.BooleanVar(value=True)
        step3_frame = ttk.LabelFrame(self.main_frame, text="Step 3: Face and Body Identification", padding="10")
        step3_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        cb = ttk.Checkbutton(
            step3_frame,
            text="Enable Face and Body Identification",
            variable=self.face_body_enabled_var
        )
        cb.grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)

        self.status_step_3 = ttk.Label(step3_frame)
        self.status_step_3.grid(row=0, column=3, sticky=tk.E, padx=10)

        self.crop_type_label = ttk.Label(step3_frame, text="Crop Type:")
        self.crop_type_label.grid(row=1, column=0, sticky=tk.W, padx=(0, 5), pady=2)

        self.crop_type_var = tk.StringVar(value="square")
        self.crop_type_menu = ttk.Combobox(
            step3_frame,
            textvariable=self.crop_type_var,
            state="readonly",
            values=["square", "maxspace", "both"]
        )
        self.crop_type_menu.grid(row=1, column=1, sticky=tk.W, padx=5, pady=2)

        self.detection_target_label = ttk.Label(step3_frame, text="Detection Target:")
        self.detection_target_label.grid(row=2, column=0, sticky=tk.W, padx=(0, 5), pady=2)

        self.detection_target_var = tk.StringVar(value="body_or_face")
        self.detection_target_menu = ttk.Combobox(
            step3_frame,
            textvariable=self.detection_target_var,
            state="readonly",
            values=["body_or_face", "face_only"]
        )
        self.detection_target_menu.grid(row=2, column=1, sticky=tk.W, padx=5, pady=2)

        self.method_label = ttk.Label(step3_frame, text="Method:")
        self.method_label.grid(row=3, column=0, sticky=tk.W, padx=(0, 5), pady=2)

        self.method_var = tk.StringVar(value="simple")
        self.method_menu = ttk.Combobox(
            step3_frame,
            textvariable=self.method_var,
            state="readonly",
            values=["simple", "yolo"]
        )
        self.method_menu.grid(row=3, column=1, sticky=tk.W, padx=5, pady=2)

        self.body_model_var = tk.StringVar(value="yolov8n")
        self.face_model_var = tk.StringVar(value="yolov8n-face-lindevs")

        self.body_model_menu = ttk.Combobox(
            step3_frame,
            textvariable=self.body_model_var,
            state="readonly",
            values=["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"]
        )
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
                # "dlib",
                # "mtcnn",
            ]
        )

        self.body_label = ttk.Label(step3_frame, text="YOLO Body Model:")
        self.face_label = ttk.Label(step3_frame, text="YOLO Face Model:")

        def update_yolo_dropdowns(*_):
            if self.method_var.get() == "yolo" and self.face_body_enabled_var.get():
                # Show face model always for YOLO
                self.face_label.grid(row=5, column=0, sticky=tk.W, padx=(0, 5), pady=2)
                self.face_model_menu.grid(row=5, column=1, sticky=tk.W, padx=5, pady=2)

                # Show body model only when body detection is relevant
                if self.detection_target_var.get() == "body_or_face":
                    self.body_label.grid(row=4, column=0, sticky=tk.W, padx=(0, 5), pady=2)
                    self.body_model_menu.grid(row=4, column=1, sticky=tk.W, padx=5, pady=2)
                else:
                    self.body_label.grid_remove()
                    self.body_model_menu.grid_remove()
            else:
                self.body_label.grid_remove()
                self.body_model_menu.grid_remove()
                self.face_label.grid_remove()
                self.face_model_menu.grid_remove()

        self.detection_target_var.trace_add('write', lambda *_: update_yolo_dropdowns())
        self.method_var.trace_add('write', lambda *_: update_yolo_dropdowns())

        # Only last column stretches, so others stay left-aligned
        step3_frame.grid_columnconfigure(2, weight=1)

        def update_step3_fields(*_):
            enabled = self.face_body_enabled_var.get()
            self.status_step_3.config(
                text="✓ Enabled" if enabled else "⏸ Disabled",
                foreground="green" if enabled else "gray"
            )

            # Show/hide crop type and method
            if enabled:
                self.crop_type_label.grid()
                self.crop_type_menu.grid()
                self.detection_target_label.grid()
                self.detection_target_menu.grid()
                self.method_label.grid()
                self.method_menu.grid()
            else:
                self.crop_type_label.grid_remove()
                self.crop_type_menu.grid_remove()
                self.detection_target_label.grid_remove()
                self.detection_target_menu.grid_remove()
                self.method_label.grid_remove()
                self.method_menu.grid_remove()

            # Also update YOLO dropdowns visibility
            update_yolo_dropdowns()

        self.face_body_enabled_var.trace_add('write', lambda *_: update_step3_fields())
        update_step3_fields()

    def _setup_step4(self):
        self.normalization_enabled_var = tk.BooleanVar(value=True)
        step4_frame = ttk.LabelFrame(self.main_frame, text="Step 4: Normalization", padding="10")
        step4_frame.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        cb = ttk.Checkbutton(
            step4_frame,
            text="Enable Normalization",
            variable=self.normalization_enabled_var
        )
        cb.grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)

        self.status_step_4 = ttk.Label(step4_frame)
        self.status_step_4.grid(row=0, column=2, sticky=tk.E, padx=10)

        self.norm_size_label = ttk.Label(step4_frame, text="Size:")
        self.norm_size_label.grid(row=1, column=0, sticky=tk.W, padx=(0, 5), pady=2)

        self.normalization_size_var = tk.StringVar(value="512")
        self.normalization_size_menu = ttk.Combobox(
            step4_frame,
            textvariable=self.normalization_size_var,
            state="readonly",
            values=["512", "768"]
        )
        self.normalization_size_menu.grid(row=1, column=1, sticky=tk.W, padx=5, pady=2)
        # Only last column stretches, so others stay left-aligned
        step4_frame.grid_columnconfigure(1, weight=1)

        def update_status_4(*_):
            enabled = self.normalization_enabled_var.get()
            self.status_step_4.config(
                text="✓ Enabled" if enabled else "⏸ Disabled",
                foreground="green" if enabled else "gray"
            )
            if enabled:
                self.norm_size_label.grid()
                self.normalization_size_menu.grid()
            else:
                self.norm_size_label.grid_remove()
                self.normalization_size_menu.grid_remove()

        self.normalization_enabled_var.trace_add('write', lambda *_: update_status_4())
        update_status_4()

    def _setup_step5(self):
        self.caption_enabled_var = tk.BooleanVar(value=True)
        self.caption_face_only_var = tk.BooleanVar(value=False)
        self.caption_face_expand_var = tk.StringVar(value="0.35")

        step5_frame = ttk.LabelFrame(self.main_frame, text="Step 5: Caption Generation", padding="10")
        step5_frame.grid(row=5, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)

        cb = ttk.Checkbutton(
            step5_frame,
            text="Enable Caption Generation",
            variable=self.caption_enabled_var
        )
        cb.grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)

        self.status_step_5 = ttk.Label(step5_frame)
        self.status_step_5.grid(row=0, column=2, sticky=tk.E, padx=10)

        self.caption_mode_label = ttk.Label(step5_frame, text="Mode:")
        self.caption_mode_label.grid(row=1, column=0, sticky=tk.W, padx=(0, 5), pady=2)

        self.caption_mode_var = tk.StringVar(value="concise")
        self.caption_mode_menu = ttk.Combobox(
            step5_frame,
            textvariable=self.caption_mode_var,
            state="readonly",
            values=["concise", "descriptive"]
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
            ]
        )
        self.caption_model_menu.grid(row=2, column=1, sticky=tk.W, padx=5, pady=2)

        self.caption_max_image_size_label = ttk.Label(step5_frame, text="Max Image Size (VRAM control):")
        self.caption_max_image_size_label.grid(row=3, column=0, sticky=tk.W, padx=(0, 5), pady=2)

        self.caption_max_image_size_var = tk.StringVar(value="1024")
        self.caption_max_image_size_menu = ttk.Combobox(
            step5_frame,
            textvariable=self.caption_max_image_size_var,
            state="readonly",
            values=["512", "768", "1024", "1280", "1536", "2048"]
        )
        self.caption_max_image_size_menu.grid(row=3, column=1, sticky=tk.W, padx=5, pady=2)

        self.caption_face_only_check = ttk.Checkbutton(
            step5_frame,
            text="Face Only Captioning",
            variable=self.caption_face_only_var
        )
        self.caption_face_only_check.grid(row=4, column=0, sticky=tk.W, padx=5, pady=2)

        self.caption_face_expand_label = ttk.Label(step5_frame, text="Face Expand:")
        self.caption_face_expand_label.grid(row=5, column=0, sticky=tk.W, padx=(0, 5), pady=2)

        self.caption_face_expand_menu = ttk.Combobox(
            step5_frame,
            textvariable=self.caption_face_expand_var,
            state="readonly",
            values=["0.15", "0.25", "0.35", "0.50", "0.75", "1.0"]
        )
        self.caption_face_expand_menu.grid(row=5, column=1, sticky=tk.W, padx=5, pady=2)

        # Only last column stretches, so others stay left-aligned
        step5_frame.grid_columnconfigure(1, weight=1)

        def update_status_5(*_):
            enabled = self.caption_enabled_var.get()
            self.status_step_5.config(
                text="✓ Enabled" if enabled else "⏸ Disabled",
                foreground="green" if enabled else "gray"
            )

            if enabled:
                self.caption_mode_label.grid()
                self.caption_mode_menu.grid()
                self.caption_model_label.grid()
                self.caption_model_menu.grid()
                self.caption_max_image_size_label.grid()
                self.caption_max_image_size_menu.grid()
                self.caption_face_only_check.grid()
                self.caption_face_expand_label.grid()
                self.caption_face_expand_menu.grid()
            else:
                self.caption_mode_label.grid_remove()
                self.caption_mode_menu.grid_remove()
                self.caption_model_label.grid_remove()
                self.caption_model_menu.grid_remove()
                self.caption_max_image_size_label.grid_remove()
                self.caption_max_image_size_menu.grid_remove()
                self.caption_face_only_check.grid_remove()
                self.caption_face_expand_label.grid_remove()
                self.caption_face_expand_menu.grid_remove()

        self.caption_enabled_var.trace_add('write', lambda *_: update_status_5())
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
        from .markdown_formatter import SimpleMarkdownText

        help_win = tk.Toplevel(self.root)
        help_win.title("Help / FAQ")
        help_win.geometry("900x1250")
        help_win.resizable(True, True)

        import tkinter.font as tkfont
        default_font = tkfont.nametofont("TkDefaultFont")
        text = SimpleMarkdownText(help_win, wrap=tk.WORD, font=default_font)
        text.pack(expand=True, fill=tk.BOTH, padx=10, pady=10)

        md_path = os.path.join(os.path.dirname(__file__), 'help_faq_data_preparation.md')
        try:
            with open(md_path, 'r', encoding='utf-8') as f:
                help_content = f.read()
        except Exception as e:
            help_content = f"Help content could not be loaded.\n\nError: {e}"

        text.insert_markdown(help_content)
        text.config(state="disabled")
        ttk.Button(help_win, text="Close", command=help_win.destroy).pack(pady=10)

    def select_dataset_folder(self):
        folder_selected = filedialog.askdirectory(title="Select Dataset Folder")
        if folder_selected:
            folder_selected = folder_selected.rstrip('/\\')  # Remove trailing slashes
            self.dataset_folder = folder_selected
            self.dataset_folder_var.set(folder_selected)
            messagebox.showinfo("Dataset Folder Selected", f"Selected folder:\n{folder_selected}")

    def run_all(self):
        # Always get the folder from the entry (user may have pasted/edited it)
        folder_path = self.dataset_folder_var.get().strip()
        folder_path = folder_path.rstrip('/\\')  # Remove trailing slashes

        if folder_path:
            self.dataset_folder = folder_path
            messagebox.showinfo("Processing", "Running all steps...")
            try:
                # Map UI fields to DataPreparationPipeline real params
                step2_variant = self.method_var.get()  # 'simple' or 'yolo'
                step2_crop_type = self.crop_type_var.get() if self.face_body_enabled_var.get() else "square"
                step2_model_body = self.body_model_var.get() if step2_variant == "yolo" else "yolov8n"
                step2_model_face = self.face_model_var.get() if step2_variant == "yolo" else "dlib"
                step2_detection_target = self.detection_target_var.get() if self.face_body_enabled_var.get() else "body_or_face"

                step3_size = int(self.normalization_size_var.get()) if self.normalization_enabled_var.get() else 512
                step4_mode = self.caption_mode_var.get() if self.caption_enabled_var.get() else "concise"
                step4_model = self.caption_model_var.get() if self.caption_enabled_var.get() else "blip-base"
                step4_max_image_size = int(self.caption_max_image_size_var.get()) if self.caption_enabled_var.get() else 1024
                step4_face_only = self.caption_face_only_var.get() if self.caption_enabled_var.get() else False
                step4_face_expand = float(self.caption_face_expand_var.get()) if self.caption_enabled_var.get() else 0.35

                processor = DataPreparationPipeline(
                    step2_variant=step2_variant,
                    step2_crop_type=step2_crop_type,
                    step2_model_body=step2_model_body,
                    step2_model_face=step2_model_face,
                    step2_detection_target=step2_detection_target,
                    step3_size=step3_size,
                    step4_mode=step4_mode,
                    step4_model=step4_model,
                    step4_max_image_size=step4_max_image_size,
                    step4_face_only=step4_face_only,
                    step4_face_expand=step4_face_expand
                )

                # Dynamically select steps based on enabled UI variables
                steps_to_run = []
                if self.square_padding_var.get():
                    steps_to_run.append(1)
                if self.face_body_enabled_var.get():
                    steps_to_run.append(2)
                if self.normalization_enabled_var.get():
                    steps_to_run.append(3)
                if self.caption_enabled_var.get():
                    steps_to_run.append(4)

                if not steps_to_run:
                    messagebox.showwarning("Warning", "No steps are enabled. Please enable at least one step.")
                    return

                output_path = self.dataset_folder + "_processed"
                if self.face_body_enabled_var.get() and self.detection_target_var.get() == "face_only":
                    output_path += "_face"

                processor.run(
                    input_path=self.dataset_folder,
                    output_path=output_path,
                    steps_to_run=steps_to_run
                )
                messagebox.showinfo("Success", "Processing completed successfully!")
            except Exception as e:
                messagebox.showerror("Error", f"An error occurred:\n{str(e)}")
        else:
            messagebox.showwarning("Warning", "Please select a dataset folder first.")

    def reset_all(self):
        # Reset all step status indicators (steps 2-6)
        for i in range(2, 7):
            status_label = getattr(self, f"status_step_{i}", None)
            if status_label:
                status_label.config(text="⏸ Pending", foreground="gray")

        # Reset checkboxes to default values
        self.square_padding_var.set(True)
        self.face_body_enabled_var.set(True)
        self.normalization_enabled_var.set(True)
        self.caption_enabled_var.set(True)

        # Reset dropdowns (comboboxes) to default values
        self.crop_type_var.set("square")
        self.method_var.set("simple")
        self.body_model_var.set("yolov8n")
        self.face_model_var.set("yolov8n-face-lindevs")
        self.detection_target_var.set("body_or_face")
        self.normalization_size_var.set("512")
        self.caption_mode_var.set("concise")
        self.caption_model_var.set("blip-base")
        self.caption_max_image_size_var.set("1024")
        self.caption_face_only_var.set(False)
        self.caption_face_expand_var.set("0.35")

        # Reset dataset folder selection and entry
        self.dataset_folder = None
        if hasattr(self, 'dataset_folder_var'):
            self.dataset_folder_var.set("")

        # If you have any text entry widgets, reset them here (example):
        # self.some_entry_var.set("")

if __name__ == "__main__":
    root = tk.Tk()
    app = TextualInversionDataPreparationUI(root)
    root.mainloop()
