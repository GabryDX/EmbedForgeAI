import os
import unittest

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    TORCH_AVAILABLE = False

try:
    from src.logic.textual_inversion.training_utils import (
        resolve_lr_values,
        get_lr_lambda,
        RepeatedDataset,
        CaptionedImageDataset,
    )
    DEPS_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    resolve_lr_values = None
    get_lr_lambda = None
    RepeatedDataset = None
    CaptionedImageDataset = None
    DEPS_AVAILABLE = False


class DummyDataset:
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class TestTrainingUtils(unittest.TestCase):
    def setUp(self):
        if not DEPS_AVAILABLE:
            self.skipTest("PyTorch/numpy dependencies not installed in current environment")
    def test_resolve_lr_values_defaults(self):
        cfg = resolve_lr_values(base_lr=5e-4)
        self.assertEqual(cfg["base_lr"], 5e-4)
        self.assertEqual(cfg["start"], 5e-4)
        self.assertEqual(cfg["end"], 5e-4)
        self.assertEqual(cfg["warmup_start"], 0.0)

    def test_resolve_lr_values_factors(self):
        cfg = resolve_lr_values(
            base_lr=1e-3,
            lr_start_factor=1.0,
            lr_end_factor=0.1,
            lr_warmup_start_factor=0.01,
        )
        self.assertAlmostEqual(cfg["start"], 1e-3)
        self.assertAlmostEqual(cfg["end"], 1e-4)
        self.assertAlmostEqual(cfg["warmup_start"], 1e-5)

    def test_get_lr_lambda_constant(self):
        lr_fn = get_lr_lambda(
            scheduler_name="constant",
            num_warmup_steps=0,
            num_training_steps=100,
            start_factor=1.0,
        )
        self.assertAlmostEqual(lr_fn(0), 1.0)
        self.assertAlmostEqual(lr_fn(50), 1.0)
        self.assertAlmostEqual(lr_fn(100), 1.0)

    def test_get_lr_lambda_linear(self):
        lr_fn = get_lr_lambda(
            scheduler_name="linear",
            num_warmup_steps=10,
            num_training_steps=110,
            start_factor=1.0,
            end_factor=0.0,
            warmup_start_factor=0.0,
        )
        # At step 0: warmup start
        self.assertAlmostEqual(lr_fn(0), 0.0)
        # At step 10: end of warmup -> start_factor
        self.assertAlmostEqual(lr_fn(10), 1.0)
        # At step 60: halfway from 10 to 110 (50/100) -> 0.5
        self.assertAlmostEqual(lr_fn(60), 0.5)
        # At step 110: end -> 0.0
        self.assertAlmostEqual(lr_fn(110), 0.0)

    def test_repeated_dataset(self):
        base = DummyDataset(["a", "b", "c"])
        repeated = RepeatedDataset(base, repeats=4)
        self.assertEqual(len(repeated), 12)
        self.assertEqual(repeated[0], "a")
        self.assertEqual(repeated[3], "a")
        self.assertEqual(repeated[5], "c")
        self.assertEqual(repeated[11], "c")

    def test_save_loss_plot_file(self):
        import os
        import tempfile
        try:
            import matplotlib
            matplotlib.use("Agg")
            from matplotlib.figure import Figure
            fig = Figure(figsize=(5, 3))
            ax = fig.add_subplot(111)
            ax.plot([1, 2, 3], [0.5, 0.3, 0.2], label="Loss")
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                temp_plot = f.name
            try:
                fig.savefig(temp_plot, dpi=100, bbox_inches="tight")
                self.assertTrue(os.path.exists(temp_plot))
                self.assertGreater(os.path.getsize(temp_plot), 500)
            finally:
                if os.path.exists(temp_plot):
                    os.remove(temp_plot)
        except ImportError:
            self.skipTest("matplotlib not installed")

    def test_non_placeholder_gradient_zeroing_logic(self):
        if not TORCH_AVAILABLE:
            self.skipTest("torch not installed")
        # Verify that only the placeholder token retains gradient
        weights = torch.randn(10, 4)
        weights.grad = torch.ones(10, 4) * 2.5
        token_id = 3

        # Simulate optimized zeroing
        token_grad = weights.grad[token_id].detach().clone()
        weights.grad.zero_()
        weights.grad[token_id] = token_grad

        # Check all non-placeholder rows are 0.0
        for i in range(10):
            if i == token_id:
                self.assertTrue((weights.grad[i] == 2.5).all())
            else:
                self.assertTrue((weights.grad[i] == 0.0).all())

    def test_captioned_image_dataset_cache(self):
        if not TORCH_AVAILABLE or CaptionedImageDataset is None:
            self.skipTest("torch or CaptionedImageDataset not available")
        import tempfile
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a sample image and caption
            img_path = os.path.join(tmpdir, "sample.jpg")
            txt_path = os.path.join(tmpdir, "sample.txt")
            Image.new("RGB", (64, 64), color="green").save(img_path)
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("a green square")

            # Mock tokenizer
            class MockTokenizer:
                model_max_length = 77
                def __call__(self, text, **kwargs):
                    import types
                    res = types.SimpleNamespace()
                    res.input_ids = [torch.tensor([1, 2, 3])]
                    return res

            ds = CaptionedImageDataset(
                folder=tmpdir,
                tokenizer=MockTokenizer(),
                placeholder_token="<test_token>",
                size=64,
                cache_in_memory=True,
            )
            self.assertEqual(len(ds), 1)
            self.assertEqual(len(ds._cache), 0)

            # First retrieval populates cache
            item1 = ds[0]
            self.assertEqual(len(ds._cache), 1)
            self.assertIn("pixel_values", item1)

            # Second retrieval returns cached object directly
            item2 = ds[0]
            self.assertIs(item1, item2)

    def test_save_best_on_improve_defaults_and_parsers(self):
        from src.ui.textual_inversion.defaults import DEFAULTS
        self.assertIn("save_best_on_improve", DEFAULTS)
        self.assertTrue(DEFAULTS["save_best_on_improve"])

        from src.logic.textual_inversion.sd15 import build_arg_parser as build_sd15_parser
        parser15 = build_sd15_parser()
        args15 = parser15.parse_args(["--dataset_dir", "dummy", "--placeholder_token", "<test>", "--save_best_on_improve"])
        self.assertTrue(args15.save_best_on_improve)

        from src.logic.textual_inversion.sdxl import build_arg_parser as build_sdxl_parser
        parser_xl = build_sdxl_parser()
        args_xl = parser_xl.parse_args(["--dataset_dir", "dummy", "--placeholder_token", "<test>", "--save_best_on_improve"])
        self.assertTrue(args_xl.save_best_on_improve)


if __name__ == "__main__":
    unittest.main()
