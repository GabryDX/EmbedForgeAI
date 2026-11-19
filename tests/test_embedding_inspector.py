import os
import tempfile
import unittest

import torch

try:
    import safetensors.torch
    SAFETENSORS_AVAILABLE = True
except ImportError:
    SAFETENSORS_AVAILABLE = False

from src.logic.embedding_inspector import format_embedding_report, inspect_embedding_file


class TestEmbeddingInspector(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_inspect_missing_file(self):
        res = inspect_embedding_file("/path/does/not/exist.safetensors")
        self.assertFalse(res["exists"])
        self.assertIn("File not found", res["error"])

    def test_inspect_unsupported_format(self):
        fake_file = os.path.join(self.temp_dir.name, "model.txt")
        with open(fake_file, "w") as f:
            f.write("not an embedding")
        res = inspect_embedding_file(fake_file)
        self.assertTrue(res["exists"])
        self.assertFalse(res["is_valid"])
        self.assertIn("Unsupported file extension", res["error"])

    @unittest.skipUnless(SAFETENSORS_AVAILABLE, "safetensors not installed")
    def test_inspect_sd15_safetensors(self):
        file_path = os.path.join(self.temp_dir.name, "learned_embeds_mytoken.safetensors")
        emb_tensor = torch.randn(1, 768)
        tensors = {"emb_params": emb_tensor, "<mytoken>": emb_tensor.clone()}
        metadata = {"sd_model": "sd15", "placeholder_token": "<mytoken>"}
        safetensors.torch.save_file(tensors, file_path, metadata=metadata)

        res = inspect_embedding_file(file_path)
        self.assertTrue(res["exists"])
        self.assertTrue(res["is_valid"])
        self.assertEqual(res["model_family"], "Stable Diffusion 1.5")
        self.assertEqual(res["placeholder_token"], "<mytoken>")
        self.assertFalse(res["has_nan"])
        self.assertFalse(res["has_inf"])
        self.assertIn("Healthy", res["status"])
        self.assertIn("<mytoken>", res["webui_syntax"])
        self.assertIn("embedding:learned_embeds_mytoken", res["comfyui_syntax"])

        report = format_embedding_report(res)
        self.assertIn("EmbedForgeAI Embedding Inspector Report", report)
        self.assertIn("Stable Diffusion 1.5", report)

    @unittest.skipUnless(SAFETENSORS_AVAILABLE, "safetensors not installed")
    def test_inspect_sdxl_safetensors(self):
        file_path = os.path.join(self.temp_dir.name, "learned_embeds_hero.safetensors")
        clip_l = torch.randn(1, 768)
        clip_g = torch.randn(1, 1280)
        tensors = {"clip_l": clip_l, "clip_g": clip_g}
        metadata = {"sd_model": "sdxl", "placeholder_token": "<hero>"}
        safetensors.torch.save_file(tensors, file_path, metadata=metadata)

        res = inspect_embedding_file(file_path)
        self.assertTrue(res["exists"])
        self.assertTrue(res["is_valid"])
        self.assertEqual(res["model_family"], "SDXL 1.0")
        self.assertEqual(res["placeholder_token"], "<hero>")
        self.assertIn("clip_l", res["tensors"])
        self.assertIn("clip_g", res["tensors"])
        self.assertEqual(res["tensors"]["clip_l"]["shape"], [1, 768])
        self.assertEqual(res["tensors"]["clip_g"]["shape"], [1, 1280])

    def test_inspect_pt_file(self):
        file_path = os.path.join(self.temp_dir.name, "learned_embeds_concept.pt")
        tensor = torch.randn(768)
        torch.save({"<concept>": tensor}, file_path)

        res = inspect_embedding_file(file_path)
        self.assertTrue(res["exists"])
        self.assertTrue(res["is_valid"])
        self.assertEqual(res["model_family"], "Stable Diffusion 1.5 (CLIP-L 768-dim)")
        self.assertEqual(res["placeholder_token"], "<concept>")

    @unittest.skipUnless(SAFETENSORS_AVAILABLE, "safetensors not installed")
    def test_inspect_corrupted_nan_tensor(self):
        file_path = os.path.join(self.temp_dir.name, "corrupted.safetensors")
        bad_tensor = torch.tensor([1.0, float("nan"), 3.0])
        safetensors.torch.save_file({"emb_params": bad_tensor}, file_path)

        res = inspect_embedding_file(file_path)
        self.assertTrue(res["has_nan"])
        self.assertIn("Corrupted", res["status"])
        self.assertEqual(res["status_color"], "red")


if __name__ == "__main__":
    unittest.main()
