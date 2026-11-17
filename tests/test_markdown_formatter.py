import unittest

try:
    import tkinter as tk
    from src.ui.markdown_formatter import SimpleMarkdownText
    TKINTER_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    tk = None
    SimpleMarkdownText = None
    TKINTER_AVAILABLE = False


class TestMarkdownFormatter(unittest.TestCase):
    def setUp(self):
        if not TKINTER_AVAILABLE:
            self.skipTest("Tkinter is not installed on this system")
        try:
            self.root = tk.Tk()
        except Exception:
            self.skipTest("Tkinter display not available")

    def tearDown(self):
        if hasattr(self, "root") and self.root:
            self.root.destroy()

    def test_heading_tags_exist(self):
        widget = SimpleMarkdownText(self.root)
        tags = widget.tag_names()
        self.assertIn("#", tags)
        self.assertIn("##", tags)
        self.assertIn("###", tags)
        self.assertNotIn("", tags)

    def test_markdown_insertion(self):
        widget = SimpleMarkdownText(self.root)
        widget.insert_markdown("# Title\n## Subtitle\n* Bullet item\n1. Numbered item")
        content = widget.get("1.0", tk.END)
        self.assertIn("Title", content)
        self.assertIn("Subtitle", content)
        self.assertIn("Bullet item", content)
        self.assertIn("Numbered item", content)


if __name__ == "__main__":
    unittest.main()
