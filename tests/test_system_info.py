import os
import tempfile
import unittest
from unittest.mock import patch
from src.logic.system_info import (
    format_diagnostics_report,
    free_vram_cache,
    get_system_diagnostics,
    load_dotenv_if_present,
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
        self.assertIn("sdpa_available", diag)
        self.assertIn("disk_free_gb", diag)
        self.assertIn("disk_total_gb", diag)
        self.assertGreater(diag["disk_total_gb"], 0)

    def test_format_diagnostics_report(self):
        diag = {
            "os": "Linux 6.0",
            "python": "3.10.0",
            "cpu_count": 8,
            "torch_version": "2.1.0",
            "cuda_available": True,
            "cuda_version": "12.1",
            "gpu_name": "NVIDIA GeForce RTX 4090",
            "gpu_vram_total_gb": 24.0,
            "gpu_vram_free_gb": 20.5,
            "gpu_vram_percent": 14.6,
            "disk_free_gb": 150.0,
            "disk_total_gb": 500.0,
            "disk_percent": 70.0,
            "recommendation": "Ready for SD 1.5 and SDXL 1.0 training (Adequate VRAM).",
        }
        report = format_diagnostics_report(diag)
        self.assertIn("EmbedForgeAI System Diagnostics", report)
        self.assertIn("Linux 6.0", report)
        self.assertIn("3.10.0", report)
        self.assertIn("RTX 4090", report)
        self.assertIn("20.50 GB free", report)
        self.assertIn("150.00 GB free", report)
        self.assertIn("Ready for SD 1.5", report)

    def test_open_folder_in_file_manager_invalid_path(self):
        self.assertFalse(open_folder_in_file_manager(""))
        self.assertFalse(open_folder_in_file_manager("/path/that/does/not/exist/anywhere"))

    @patch("subprocess.run")
    def test_open_folder_in_file_manager_success(self, mock_run):
        mock_run.return_value = None
        self.assertTrue(open_folder_in_file_manager("."))

    def test_load_dotenv_non_existent(self):
        result = load_dotenv_if_present("/path/to/nonexistent/.env")
        self.assertEqual(result, {})

    def test_load_dotenv_valid_parsing(self):
        with tempfile.NamedTemporaryFile("w", delete=False) as f:
            f.write("# Sample comment\n\nTEST_EMBED_KEY_1=my_secret_token\nTEST_EMBED_KEY_2='quoted_value'\n")
            temp_path = f.name

        try:
            # Clean up prior state if set
            os.environ.pop("TEST_EMBED_KEY_1", None)
            os.environ.pop("TEST_EMBED_KEY_2", None)

            loaded = load_dotenv_if_present(temp_path)
            self.assertEqual(loaded.get("TEST_EMBED_KEY_1"), "my_secret_token")
            self.assertEqual(loaded.get("TEST_EMBED_KEY_2"), "quoted_value")
            self.assertEqual(os.environ.get("TEST_EMBED_KEY_1"), "my_secret_token")
            self.assertEqual(os.environ.get("TEST_EMBED_KEY_2"), "quoted_value")
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            os.environ.pop("TEST_EMBED_KEY_1", None)
            os.environ.pop("TEST_EMBED_KEY_2", None)

    def test_load_dotenv_preserve_existing(self):
        os.environ["TEST_PREEXISTING"] = "initial_val"
        with tempfile.NamedTemporaryFile("w", delete=False) as f:
            f.write("TEST_PREEXISTING=new_val\n")
            temp_path = f.name

        try:
            loaded = load_dotenv_if_present(temp_path)
            self.assertNotIn("TEST_PREEXISTING", loaded)
            self.assertEqual(os.environ.get("TEST_PREEXISTING"), "initial_val")
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            os.environ.pop("TEST_PREEXISTING", None)

    def test_free_vram_cache(self):
        result = free_vram_cache()
        self.assertIsInstance(result, dict)
        self.assertIn("cuda_available", result)
        self.assertIn("freed_gb", result)
        self.assertIn("message", result)


if __name__ == "__main__":
    unittest.main()
