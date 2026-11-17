import tkinter as tk
from tkinter import ttk


def open_child_window(import_path, class_name):
    module = __import__(import_path, fromlist=[class_name])
    cls = getattr(module, class_name)
    win = tk.Toplevel()
    cls(win)

def open_data_preparation_window():
    open_child_window('src.ui.ui_data_preparation', 'TextualInversionDataPreparationUI')

def open_train_textual_inversion_window():
    open_child_window('src.ui.textual_inversion', 'TextualInversionTrainingUI')

class TextualInversionUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Stable Diffusion Textual Inversion Manager")
        self.setup_ui()
        self.root.update_idletasks()  # Ensure widgets are drawn
        self.root.geometry("")  # Resize to fit content
        self.center_window()

    def center_window(self):
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f"{width}x{height}+{x}+{y}")

    def setup_ui(self):
        self.main_frame = ttk.Frame(self.root, padding="10")
        self.main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        ttk.Label(
            self.main_frame,
            text="Textual Inversion Embedding Manager",
            font=("Arial", 14, "bold")
        ).grid(row=0, column=0, columnspan=2, pady=10)

        # Step 1: Data Preparation
        step1_frame = ttk.LabelFrame(self.main_frame, text="Step 1: Data Preparation", padding="10")
        step1_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        ttk.Button(
            step1_frame,
            text="Open Data Preparation UI",
            command=open_data_preparation_window
        ).pack(padx=10, pady=5)

        # Step 2: Train Textual Inversion
        step2_frame = ttk.LabelFrame(self.main_frame, text="Step 2: Train Textual Inversion", padding="10")
        step2_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        ttk.Button(
            step2_frame,
            text="Open Training UI",
            command=open_train_textual_inversion_window
        ).pack(padx=10, pady=5)


def main():
    from src.logic.system_info import load_dotenv_if_present
    load_dotenv_if_present()
    root = tk.Tk()
    _ = TextualInversionUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
