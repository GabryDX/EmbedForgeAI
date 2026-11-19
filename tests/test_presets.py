import unittest
from src.logic.training_presets import (
    TRAINING_PRESETS,
    PRESET_NAMES,
    apply_training_preset,
)


class MockVar:
    def __init__(self, val=None):
        self.val = val

    def get(self):
        return self.val

    def set(self, val):
        self.val = val


class MockUI:
    def __init__(self):
        self.model_family_var = MockVar("sd15")
        self.pretrained_model_var = MockVar("")
        self.resolution_var = MockVar(512)
        self.learning_rate_var = MockVar(1e-4)
        self.train_batch_size_var = MockVar(1)
        self.gradient_accumulation_steps_var = MockVar(1)
        self.max_train_steps_var = MockVar(1000)
        self.lr_scheduler_var = MockVar("constant")
        self.lr_warmup_steps_var = MockVar(0)
        self.repeats_var = MockVar(100)
        self.caption_prefix_var = MockVar("")
        self.mixed_precision_var = MockVar("no")
        self.enable_attention_slicing_var = MockVar(False)
        self.enable_vae_slicing_var = MockVar(False)
        self.enable_vae_tiling_var = MockVar(False)
        self.enable_xformers_var = MockVar(False)
        self.model_family_changed_called = False

    def on_model_family_changed(self):
        self.model_family_changed_called = True


class TestTrainingPresets(unittest.TestCase):
    def test_preset_definitions(self):
        self.assertIn("(Custom / Manual)", PRESET_NAMES)
        self.assertGreater(len(TRAINING_PRESETS), 2)
        self.assertIn("👤 Face / Portrait (SD 1.5)", TRAINING_PRESETS)
        self.assertIn("🎨 Art Style / Aesthetic (SD 1.5)", TRAINING_PRESETS)
        self.assertIn("🚀 Character / Concept (SDXL 1024px)", TRAINING_PRESETS)
        self.assertIn("⚡ Low VRAM Budget (6-8 GB GPU)", TRAINING_PRESETS)
        self.assertIn("🎯 Pascal / GTX 1080 Ti (SD 1.5)", TRAINING_PRESETS)

    def test_apply_pascal_preset(self):
        ui = MockUI()
        success = apply_training_preset(ui, "🎯 Pascal / GTX 1080 Ti (SD 1.5)")
        self.assertTrue(success)
        self.assertEqual(ui.model_family_var.get(), "sd15")
        self.assertEqual(ui.resolution_var.get(), 512)
        self.assertTrue(ui.enable_attention_slicing_var.get())
        self.assertTrue(ui.enable_vae_slicing_var.get())
        self.assertFalse(ui.enable_xformers_var.get())

    def test_apply_sdxl_preset(self):
        ui = MockUI()
        success = apply_training_preset(ui, "🚀 Character / Concept (SDXL 1024px)")
        self.assertTrue(success)
        self.assertEqual(ui.model_family_var.get(), "sdxl")
        self.assertEqual(ui.resolution_var.get(), 1024)
        self.assertEqual(ui.learning_rate_var.get(), 1e-4)
        self.assertEqual(ui.gradient_accumulation_steps_var.get(), 2)
        self.assertTrue(ui.enable_vae_slicing_var.get())
        self.assertTrue(ui.model_family_changed_called)

    def test_apply_face_preset(self):
        ui = MockUI()
        success = apply_training_preset(ui, "👤 Face / Portrait (SD 1.5)")
        self.assertTrue(success)
        self.assertEqual(ui.model_family_var.get(), "sd15")
        self.assertEqual(ui.resolution_var.get(), 512)
        self.assertEqual(ui.learning_rate_var.get(), 5e-4)
        self.assertEqual(ui.lr_scheduler_var.get(), "cosine_with_restarts")

    def test_apply_unknown_preset(self):
        ui = MockUI()
        success = apply_training_preset(ui, "NonExistentPreset")
        self.assertFalse(success)

    def test_get_recommended_preset_pascal(self):
        from unittest.mock import patch
        from src.logic.training_presets import get_recommended_preset

        with patch("src.logic.system_info.get_system_diagnostics") as mock_diag:
            mock_diag.return_value = {
                "cuda_available": True,
                "gpu_arch": "Pascal",
                "gpu_name": "GeForce GTX 1080 Ti",
                "gpu_vram_total_gb": 11.0,
            }
            rec = get_recommended_preset()
            self.assertEqual(rec, "🎯 Pascal / GTX 1080 Ti (SD 1.5)")

    def test_get_recommended_preset_low_vram(self):
        from unittest.mock import patch
        from src.logic.training_presets import get_recommended_preset

        with patch("src.logic.system_info.get_system_diagnostics") as mock_diag:
            mock_diag.return_value = {
                "cuda_available": True,
                "gpu_arch": "Ampere",
                "gpu_name": "RTX 3060",
                "gpu_vram_total_gb": 8.0,
            }
            rec = get_recommended_preset()
            self.assertEqual(rec, "⚡ Low VRAM Budget (6-8 GB GPU)")

    def test_get_recommended_preset_high_vram(self):
        from unittest.mock import patch
        from src.logic.training_presets import get_recommended_preset

        with patch("src.logic.system_info.get_system_diagnostics") as mock_diag:
            mock_diag.return_value = {
                "cuda_available": True,
                "gpu_arch": "Ada",
                "gpu_name": "RTX 4090",
                "gpu_vram_total_gb": 24.0,
            }
            rec = get_recommended_preset()
            self.assertEqual(rec, "👤 Face / Portrait (SD 1.5)")

    def test_get_recommended_preset_cpu(self):
        from unittest.mock import patch
        from src.logic.training_presets import get_recommended_preset

        with patch("src.logic.system_info.get_system_diagnostics") as mock_diag:
            mock_diag.return_value = {"cuda_available": False}
            rec = get_recommended_preset()
            self.assertEqual(rec, "(Custom / Manual)")


if __name__ == "__main__":
    unittest.main()
