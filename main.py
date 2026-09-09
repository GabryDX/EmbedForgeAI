import tkinter as tk
from src.ui.ui_main import TextualInversionUI


def main():
    root = tk.Tk()
    app = TextualInversionUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()

