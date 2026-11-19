import shutil
import tempfile
import unittest
from pathlib import Path
from PIL import Image

from src.logic.data_preparation import DataPreparationPipeline


class TestDataPreparationStreaming(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.input_dir = Path(self.test_dir) / "input"
        self.output_dir = Path(self.test_dir) / "output"
        self.input_dir.mkdir(parents=True)

        # Create two sample images (rectangular)
        img1 = Image.new("RGB", (200, 100), color="blue")
        img1.save(self.input_dir / "img1.jpg")

        img2 = Image.new("RGBA", (150, 300), color="red")
        img2.save(self.input_dir / "img2.png")

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_run_streaming_square_padding_and_normalize(self):
        pipeline = DataPreparationPipeline(step3_size=128)

        status_logs = []
        progress_calls = []

        callbacks = {
            "on_status": lambda msg: status_logs.append(msg),
            "on_progress": lambda cur, tot, text: progress_calls.append((cur, tot, text)),
        }

        pipeline.run_streaming(
            input_path=str(self.input_dir),
            output_path=str(self.output_dir),
            steps_to_run=[1, 3],
            callbacks=callbacks,
        )

        out_files = sorted(list(self.output_dir.iterdir()))
        self.assertEqual(len(out_files), 2)
        self.assertEqual([f.name for f in out_files], ["img1_squared_128.jpg", "img2_squared_128.png"])

        with Image.open(self.output_dir / "img1_squared_128.jpg") as im1:
            self.assertEqual(im1.size, (128, 128))

        with Image.open(self.output_dir / "img2_squared_128.png") as im2:
            self.assertEqual(im2.size, (128, 128))

        self.assertIn("Starting data preparation (streaming)...", status_logs)
        self.assertIn("Data preparation completed successfully!", status_logs)
        self.assertTrue(len(progress_calls) >= 2)

    def test_run_streaming_cancellation(self):
        pipeline = DataPreparationPipeline()

        stop_called = False

        def should_stop():
            nonlocal stop_called
            stop_called = True
            return True

        pipeline.run_streaming(
            input_path=str(self.input_dir),
            output_path=str(self.output_dir),
            steps_to_run=[1],
            should_stop=should_stop,
        )

        self.assertTrue(stop_called)
        # Should stop before saving images
        out_files = list(self.output_dir.iterdir())
        self.assertEqual(len(out_files), 0)

    def test_run_with_streaming_flag(self):
        pipeline = DataPreparationPipeline(step3_size=64)

        pipeline.run(
            input_path=str(self.input_dir),
            output_path=str(self.output_dir),
            steps_to_run=[1, 3],
            streaming=True,
        )

        out_files = sorted(list(self.output_dir.iterdir()))
        self.assertEqual(len(out_files), 2)
        with Image.open(self.output_dir / "img1_squared_64.jpg") as im1:
            self.assertEqual(im1.size, (64, 64))

    def test_run_streaming_preserves_existing_captions(self):
        # Create an existing caption for img1
        (self.input_dir / "img1.txt").write_text("a photo of a blue rectangle", encoding="utf-8")

        pipeline = DataPreparationPipeline(step3_size=128)
        pipeline.run_streaming(
            input_path=str(self.input_dir),
            output_path=str(self.output_dir),
            steps_to_run=[1, 3],
        )

        # Both the processed image and matching .txt caption should exist
        img_out = self.output_dir / "img1_squared_128.jpg"
        txt_out = self.output_dir / "img1_squared_128.txt"
        self.assertTrue(img_out.exists())
        self.assertTrue(txt_out.exists())
        self.assertEqual(txt_out.read_text(encoding="utf-8"), "a photo of a blue rectangle")


if __name__ == "__main__":
    unittest.main()
