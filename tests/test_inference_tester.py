import unittest
from unittest.mock import MagicMock, patch
from PIL import Image


class TestInferenceRunner(unittest.TestCase):
    @patch("diffusers.StableDiffusionPipeline.from_pretrained")
    def test_run_test_inference_sd15(self, mock_from_pretrained):
        # Create a mock pipeline returning a 512x512 PIL image
        fake_image = Image.new("RGB", (512, 512), color="purple")
        mock_pipe = MagicMock()
        mock_pipe.return_value = MagicMock(images=[fake_image])
        mock_from_pretrained.return_value = mock_pipe

        from src.logic.inference_runner import run_test_inference

        progress_msgs = []
        result = run_test_inference(
            model_id_or_path="runwayml/stable-diffusion-v1-5",
            prompt="a photo of <my_token>",
            negative_prompt="blurry",
            steps=15,
            guidance_scale=7.0,
            seed=123,
            width=512,
            height=512,
            model_family="sd15",
            progress_callback=lambda msg: progress_msgs.append(msg),
        )

        self.assertIsInstance(result, Image.Image)
        self.assertEqual(result.size, (512, 512))
        mock_from_pretrained.assert_called_once()
        self.assertTrue(mock_pipe.to.called)
        self.assertIn("Generation complete!", progress_msgs)

    @patch("diffusers.StableDiffusionXLPipeline.from_pretrained")
    def test_run_test_inference_sdxl(self, mock_from_pretrained):
        fake_image = Image.new("RGB", (1024, 1024), color="orange")
        mock_pipe = MagicMock()
        mock_pipe.return_value = MagicMock(images=[fake_image])
        mock_from_pretrained.return_value = mock_pipe

        from src.logic.inference_runner import run_test_inference

        result = run_test_inference(
            model_id_or_path="stabilityai/stable-diffusion-xl-base-1.0",
            prompt="portrait of <token>",
            steps=10,
            model_family="sdxl",
            width=1024,
            height=1024,
        )

        self.assertIsInstance(result, Image.Image)
        self.assertEqual(result.size, (1024, 1024))
        mock_from_pretrained.assert_called_once()

    def test_resolve_model_path_or_cache(self):
        import tempfile
        from pathlib import Path
        from src.logic.inference_runner import resolve_model_path_or_cache

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_step5 = Path(tmpdir) / "step5"

            # 1. Model not yet downloaded -> returns model_id and cache_dir pointing to step5
            resolved_new, cache_dir_new = resolve_model_path_or_cache("org/new-model", step5_dir=temp_step5)
            self.assertEqual(resolved_new, "org/new-model")
            self.assertEqual(cache_dir_new, str(temp_step5))

            # 2. Model with existing snapshot on disk -> returns direct snapshot path and no cache_dir
            fake_snapshot = temp_step5 / "models--test--model" / "snapshots" / "abc123hash"
            fake_snapshot.mkdir(parents=True)
            (fake_snapshot / "model_index.json").write_text("{}", encoding="utf-8")

            resolved, cache_dir = resolve_model_path_or_cache("test/model", step5_dir=temp_step5)
            self.assertEqual(resolved, str(fake_snapshot))
            self.assertIsNone(cache_dir)

            # 3. Direct directory path -> returns itself directly
            direct_resolved, direct_cache = resolve_model_path_or_cache(str(fake_snapshot))
            self.assertEqual(direct_resolved, str(fake_snapshot))
            self.assertIsNone(direct_cache)


if __name__ == "__main__":
    unittest.main()
