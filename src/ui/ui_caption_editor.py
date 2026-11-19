from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class DatasetCaptionManager:
    """
    Manages reading, writing, and deleting image-caption pairs in a dataset directory.
    Completely decoupled from Tkinter for high testability.
    """

    def __init__(self, dataset_dir: str | Path):
        self.dataset_dir = Path(dataset_dir)
        self.items: List[Path] = []
        self.refresh()

    def refresh(self) -> int:
        """Scan the dataset directory for supported images."""
        if not self.dataset_dir.exists() or not self.dataset_dir.is_dir():
            self.items = []
            return 0

        self.items = sorted(
            [
                p
                for p in self.dataset_dir.iterdir()
                if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
            ],
            key=lambda p: p.name.lower(),
        )
        return len(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def get_caption_path(self, index: int) -> Optional[Path]:
        if index < 0 or index >= len(self.items):
            return None
        img_path = self.items[index]
        return img_path.with_suffix(".txt")

    def get_item(self, index: int) -> Optional[Dict[str, Any]]:
        """Get information and current caption for an item index."""
        if index < 0 or index >= len(self.items):
            return None

        img_path = self.items[index]
        txt_path = self.get_caption_path(index)

        caption = ""
        caption_exists = False
        if txt_path and txt_path.exists():
            try:
                caption = txt_path.read_text(encoding="utf-8").strip()
                caption_exists = True
            except Exception:
                caption = ""

        width, height = 0, 0
        try:
            with Image.open(img_path) as im:
                width, height = im.size
        except Exception:
            pass

        file_size_kb = round(img_path.stat().st_size / 1024, 1)

        return {
            "index": index,
            "filename": img_path.name,
            "image_path": img_path,
            "caption_path": txt_path,
            "caption": caption,
            "caption_exists": caption_exists,
            "width": width,
            "height": height,
            "file_size_kb": file_size_kb,
        }

    def save_caption(self, index: int, caption_text: str) -> bool:
        """Save caption text to the corresponding .txt file."""
        txt_path = self.get_caption_path(index)
        if not txt_path:
            return False

        try:
            txt_path.write_text(caption_text.strip(), encoding="utf-8")
            return True
        except Exception:
            return False

    def delete_item(self, index: int) -> bool:
        """Delete image and its companion .txt caption."""
        if index < 0 or index >= len(self.items):
            return False

        img_path = self.items[index]
        txt_path = self.get_caption_path(index)

        try:
            if img_path.exists():
                img_path.unlink()
            if txt_path and txt_path.exists():
                txt_path.unlink()
            self.items.pop(index)
            return True
        except Exception:
            return False

    def search(self, query: str) -> List[int]:
        """Search for matches in filenames or caption contents."""
        q = query.strip().lower()
        if not q:
            return list(range(len(self.items)))

        matches = []
        for i in range(len(self.items)):
            item = self.get_item(i)
            if not item:
                continue
            if q in item["filename"].lower() or q in item["caption"].lower():
                matches.append(i)
        return matches


try:
    import tkinter as tk
    from tkinter import messagebox, ttk
    from PIL import ImageTk

    TK_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    tk = None  # type: ignore
    messagebox = None  # type: ignore
    ttk = None  # type: ignore
    ImageTk = None  # type: ignore
    TK_AVAILABLE = False


if TK_AVAILABLE:

    class DatasetCaptionEditorWindow(tk.Toplevel):
        """
        Visual Dataset Viewer and Caption Editor Dialog.
        Allows fast review of prepared images and editing of companion .txt captions.
        """

        def __init__(self, parent: Any, dataset_dir: str | Path):
            super().__init__(parent)
            self.title("EmbedForgeAI — Dataset Caption Editor")
            self.geometry("980x720")
            self.minsize(800, 580)

            self.manager = DatasetCaptionManager(dataset_dir)
            self.current_index = 0
            self._current_photo: Optional[ImageTk.PhotoImage] = None

            self._create_widgets()
            self._load_item(0)

            self.bind("<Control-s>", lambda _: self._save_current_caption())
            self.bind("<Left>", lambda _: self._prev_item())
            self.bind("<Right>", lambda _: self._next_item())

        def _create_widgets(self):
            # Top navigation bar
            nav_frame = ttk.Frame(self, padding="10")
            nav_frame.pack(side=tk.TOP, fill=tk.X)

            self.prev_btn = ttk.Button(nav_frame, text="◀ Previous (Left)", command=self._prev_item)
            self.prev_btn.pack(side=tk.LEFT, padx=4)

            self.next_btn = ttk.Button(nav_frame, text="Next (Right) ▶", command=self._next_item)
            self.next_btn.pack(side=tk.LEFT, padx=4)

            self.index_label = ttk.Label(nav_frame, text="No images found", font=("sans-serif", 10, "bold"))
            self.index_label.pack(side=tk.LEFT, padx=15)

            # Jump to index
            jump_frame = ttk.Frame(nav_frame)
            jump_frame.pack(side=tk.RIGHT)
            ttk.Label(jump_frame, text="Jump to #:").pack(side=tk.LEFT, padx=2)
            self.jump_var = tk.StringVar()
            self.jump_entry = ttk.Entry(jump_frame, textvariable=self.jump_var, width=6)
            self.jump_entry.pack(side=tk.LEFT, padx=2)
            self.jump_entry.bind("<Return>", lambda _: self._jump_to_index())
            ttk.Button(jump_frame, text="Go", width=4, command=self._jump_to_index).pack(side=tk.LEFT, padx=2)

            # Main content split: Left = Image, Right = Caption
            content_pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
            content_pane.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

            # Left: Image container
            left_frame = ttk.LabelFrame(content_pane, text="Image Preview", padding="10")
            content_pane.add(left_frame, weight=1)

            self.img_label = ttk.Label(left_frame, text="No Image", anchor=tk.CENTER)
            self.img_label.pack(fill=tk.BOTH, expand=True)

            self.img_info_label = ttk.Label(left_frame, text="", foreground="gray")
            self.img_info_label.pack(side=tk.BOTTOM, pady=4)

            # Right: Caption container
            right_frame = ttk.LabelFrame(content_pane, text="Caption Text (.txt)", padding="10")
            content_pane.add(right_frame, weight=1)

            # Quick tokens helper toolbar
            quick_tools = ttk.Frame(right_frame)
            quick_tools.pack(fill=tk.X, pady=(0, 5))
            ttk.Label(quick_tools, text="Insert:", font=("sans-serif", 9)).pack(side=tk.LEFT, padx=2)
            ttk.Button(quick_tools, text="<token>", width=8, command=lambda: self._insert_text("<token>")).pack(side=tk.LEFT, padx=2)
            ttk.Button(quick_tools, text="a photo of", command=lambda: self._insert_text("a photo of ")).pack(side=tk.LEFT, padx=2)
            ttk.Button(quick_tools, text="Clear", width=6, command=self._clear_caption).pack(side=tk.LEFT, padx=2)

            # Caption text editor
            text_frame = ttk.Frame(right_frame)
            text_frame.pack(fill=tk.BOTH, expand=True)

            self.caption_text = tk.Text(text_frame, wrap=tk.WORD, font=("sans-serif", 10), height=14)
            self.caption_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            self.caption_text.bind("<KeyRelease>", lambda _: self._update_stats())

            scrollbar = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.caption_text.yview)
            scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
            self.caption_text.config(yscrollcommand=scrollbar.set)

            # Stats label (words, characters)
            self.stats_label = ttk.Label(right_frame, text="Words: 0 | Chars: 0", foreground="gray")
            self.stats_label.pack(anchor=tk.W, pady=4)

            # Bottom action buttons
            btn_bar = ttk.Frame(self, padding="10")
            btn_bar.pack(side=tk.BOTTOM, fill=tk.X)

            self.save_btn = ttk.Button(btn_bar, text="💾 Save Caption (Ctrl+S)", command=self._save_current_caption)
            self.save_btn.pack(side=tk.LEFT, padx=5)

            self.delete_btn = ttk.Button(btn_bar, text="🗑️ Delete Image", command=self._delete_current_item)
            self.delete_btn.pack(side=tk.LEFT, padx=5)

            self.status_var = tk.StringVar(value="Ready")
            self.status_label = ttk.Label(btn_bar, textvariable=self.status_var, foreground="green")
            self.status_label.pack(side=tk.LEFT, padx=15)

            ttk.Button(btn_bar, text="Close", command=self.destroy).pack(side=tk.RIGHT, padx=5)

        def _load_item(self, index: int):
            if len(self.manager) == 0:
                self.index_label.config(text="No images in dataset")
                self.img_label.config(image="", text="Folder has no images")
                self.img_info_label.config(text="")
                self.caption_text.delete("1.0", tk.END)
                self._update_stats()
                return

            if index < 0:
                index = 0
            elif index >= len(self.manager):
                index = len(self.manager) - 1

            self.current_index = index
            item = self.manager.get_item(index)
            if not item:
                return

            # Update nav label
            self.index_label.config(
                text=f"Image {index + 1} of {len(self.manager)} — {item['filename']}"
            )
            self.img_info_label.config(
                text=f"Resolution: {item['width']} × {item['height']} px | Size: {item['file_size_kb']} KB"
            )

            # Load preview image
            try:
                with Image.open(item["image_path"]) as img:
                    img.thumbnail((420, 420), Image.Resampling.LANCZOS)
                    self._current_photo = ImageTk.PhotoImage(img)
                    self.img_label.config(image=self._current_photo, text="")
            except Exception as e:
                self.img_label.config(image="", text=f"Preview error:\n{e}")

            # Populate caption text
            self.caption_text.delete("1.0", tk.END)
            self.caption_text.insert("1.0", item["caption"])
            self._update_stats()
            self.status_var.set("Ready")

        def _update_stats(self):
            text = self.caption_text.get("1.0", tk.END).strip()
            chars = len(text)
            words = len(text.split()) if text else 0
            self.stats_label.config(text=f"Words: {words} | Chars: {chars}")

        def _save_current_caption(self):
            if len(self.manager) == 0:
                return
            new_caption = self.caption_text.get("1.0", tk.END).strip()
            ok = self.manager.save_caption(self.current_index, new_caption)
            if ok:
                self.status_var.set(f"Saved caption for image {self.current_index + 1}!")
            else:
                messagebox.showerror("Save Error", "Failed to write caption .txt file.")

        def _prev_item(self):
            if len(self.manager) == 0:
                return
            self._save_current_caption()
            if self.current_index > 0:
                self._load_item(self.current_index - 1)

        def _next_item(self):
            if len(self.manager) == 0:
                return
            self._save_current_caption()
            if self.current_index < len(self.manager) - 1:
                self._load_item(self.current_index + 1)

        def _jump_to_index(self):
            val = self.jump_var.get().strip()
            if not val.isdigit():
                return
            target = int(val) - 1
            self._save_current_caption()
            self._load_item(target)

        def _insert_text(self, text: str):
            self.caption_text.insert(tk.INSERT, text)
            self._update_stats()

        def _clear_caption(self):
            self.caption_text.delete("1.0", tk.END)
            self._update_stats()

        def _delete_current_item(self):
            if len(self.manager) == 0:
                return
            item = self.manager.get_item(self.current_index)
            if not item:
                return

            if messagebox.askyesno(
                "Confirm Delete",
                f"Are you sure you want to delete '{item['filename']}' and its caption file?",
            ):
                ok = self.manager.delete_item(self.current_index)
                if ok:
                    self.status_var.set(f"Deleted image {self.current_index + 1}.")
                    self._load_item(self.current_index)
                else:
                    messagebox.showerror("Error", "Could not delete image file.")
