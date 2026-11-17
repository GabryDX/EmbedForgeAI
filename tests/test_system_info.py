import unittest
from unittest.mock import patch
from src.logic.system_info import (
    get_system_diagnostics,
    format_diagnostics_report,
    open_folder_in_file_manager,
)


class TestSystemInfo(unittest.TestCase):
    def test_get_system_diagnostics(self):
        diag = get_system_diagnostics(".")
        self.assertIsInstance(diag, dict)
        self.assertIn("os", diag)
        self.assertIn("python", diag)
        self.assertIn("torch_version", diag)
        self.assertIn("cuda_available", diag)
        self.assertIn("disk_free_gb", diag)
        self.assertIn("disk_total_gb", diag)
        self.assertGreater(diag["disk_total_gb"], 0)

    def test_format_diagnostics_report(self):
        diag = {
            "os": "Linux 6.0",
            "python": "3.10.0",
            "torch_version": "2.1.0",
            "cuda_available": True,
            "gpu_name": "NVIDIA GeForce RTX 4090",
            "gpu_vram_total_gb": 24.0,
            "gpu_vram_free_gb": 20.5,
            "disk_free_gb": 150.0,
            "disk_total_gb": 500.0,
        }
        report = format_diagnostics_report(diag)
        self.assertIn("=== System & Environment Diagnostics ===", report)
        self.assertIn("Linux 6.0", report)
        self.assertIn("3.10.0", report)
        self.assertIn("RTX 4090", report)
        self.assertIn("20.5 GB free", report)
        self.assertIn("150.0 GB free", report)

    def test_open_folder_in_file_manager_invalid_path(self):
        self.assertFalse(open_folder_in_file_manager(""))
        self.assertFalse(open_folder_in_file_manager("/path/that/does/not/exist/anywhere"))

    @patch("subprocess.run")
    def test_open_folder_in_file_manager_success(self, mock_run):
        mock_run.return_value = None
        self.assertTrue(open_folder_in_file_manager("."))


if __name__ == "__main__":
    unittest.main()
