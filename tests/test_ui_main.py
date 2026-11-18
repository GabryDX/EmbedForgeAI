import unittest

try:
    import tkinter as tk
    from src.ui.ui_main import TextualInversionUI
    TKINTER_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    tk = None
    TextualInversionUI = None
    TKINTER_AVAILABLE = False


class TestUIMain(unittest.TestCase):
    def setUp(self):
        if not TKINTER_AVAILABLE:
            self.skipTest("Tkinter is not installed on this system")
        try:
            self.root = tk.Tk()
            self.root.withdraw()
        except Exception:
            self.skipTest("Tkinter display not available")

    def tearDown(self):
        if hasattr(self, "root") and self.root:
            try:
                self.root.destroy()
            except Exception:
                pass

    def test_dashboard_creation(self):
        app = TextualInversionUI(self.root)
        self.assertIn("EmbedForgeAI", self.root.title())
        self.assertTrue(hasattr(app, "hardware_status_lbl"))


if __name__ == "__main__":
    unittest.main()
