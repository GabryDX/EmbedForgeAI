import unittest

try:
    from src.logic.textual_inversion.training_utils import (
        resolve_lr_values,
        get_lr_lambda,
        RepeatedDataset,
    )
    DEPS_AVAILABLE = True
except (ImportError, ModuleNotFoundError):
    resolve_lr_values = None
    get_lr_lambda = None
    RepeatedDataset = None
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


if __name__ == "__main__":
    unittest.main()
