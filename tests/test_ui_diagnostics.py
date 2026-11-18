import unittest

try:
    import tkinter as tk
    from src.ui.ui_diagnostics import SystemDiagnosticsDialog, show_system_diagnostics_dialog
    TKINTER_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    tk = None
    SystemDiagnosticsDialog = None
    show_system_diagnostics_dialog = None
    TKINTER_AVAILABLE = False


class TestUIDiagnostics(unittest.TestCase):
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

    def test_dialog_creation_and_render(self):
        dialog = SystemDiagnosticsDialog(self.root)
        self.assertTrue(dialog.winfo_exists())
        self.assertEqual(dialog.title(), "System & Hardware Diagnostics")

        sample_diag = {
            "os": "Linux 6.0",
            "python": "3.11.0",
            "cpu_count": 16,
            "torch_version": "2.6.0",
            "cuda_available": True,
            "cuda_version": "12.4",
            "gpu_name": "NVIDIA RTX 4090",
            "gpu_vram_total_gb": 24.0,
            "gpu_vram_free_gb": 18.0,
            "gpu_vram_used_gb": 6.0,
            "gpu_vram_percent": 25.0,
            "diffusers_version": "0.20.0",
            "xformers_available": True,
            "target_path": "/tmp",
            "disk_free_gb": 200.0,
            "disk_total_gb": 500.0,
            "disk_used_gb": 300.0,
            "disk_percent": 60.0,
            "recommendation": "Ready for SDXL training.",
        }

        dialog._render_results(sample_diag)
        self.assertEqual(dialog.lbl_os.cget("text"), "Linux 6.0")
        self.assertEqual(dialog.lbl_python.cget("text"), "3.11.0")
        self.assertIn("Enabled (CUDA 12.4)", dialog.lbl_cuda.cget("text"))
        self.assertEqual(dialog.lbl_gpu_name.cget("text"), "NVIDIA RTX 4090")
        self.assertIn("18.00 GB free", dialog.lbl_vram_text.cget("text"))
        dialog.destroy()


if __name__ == "__main__":
    unittest.main()
