import os
import shutil
import tempfile
import unittest
from PIL import Image

from src.logic.image_utils import (
    inspect_dataset_folder,
    inspect_training_dataset_folder,
)


class TestDatasetInspector(unittest.TestCase):
    def setUp(self):
        self.test_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_nonexistent_directory(self):
        stats = inspect_dataset_folder("/path/does/not/exist")
        self.assertFalse(stats["exists"])
        self.assertFalse(stats["is_dir"])
        self.assertEqual(stats["image_count"], 0)

    def test_empty_directory(self):
        stats = inspect_dataset_folder(self.test_dir)
        self.assertTrue(stats["exists"])
        self.assertTrue(stats["is_dir"])
        self.assertEqual(stats["image_count"], 0)
        self.assertEqual(stats["total_files"], 0)

    def test_mixed_directory(self):
        # 1 PNG (100x100)
        im1 = Image.new("RGB", (100, 100), color="red")
        im1.save(os.path.join(self.test_dir, "img1.png"))

        # 1 JPEG (200x300)
        im2 = Image.new("RGB", (200, 300), color="blue")
        im2.save(os.path.join(self.test_dir, "img2.jpg"))

        # 1 non-image text file
        with open(os.path.join(self.test_dir, "notes.pdf"), "w") as f:
            f.write("not an image")

        stats = inspect_dataset_folder(self.test_dir)
        self.assertEqual(stats["image_count"], 2)
        self.assertEqual(stats["non_image_count"], 1)
        self.assertEqual(stats["min_res"], (100, 100))
        self.assertEqual(stats["max_res"], (200, 300))
        self.assertIn("PNG", stats["formats"])
        self.assertIn("JPEG", stats["formats"])

    def test_training_captions_inspection(self):
        # Create 2 images
        im1 = Image.new("RGB", (128, 128), color="green")
        im1.save(os.path.join(self.test_dir, "dog.png"))

        im2 = Image.new("RGB", (128, 128), color="yellow")
        im2.save(os.path.join(self.test_dir, "cat.jpg"))

        # Caption for dog.png
        with open(os.path.join(self.test_dir, "dog.txt"), "w") as f:
            f.write("a cute puppy playing outdoors")

        # Empty caption for cat.jpg
        with open(os.path.join(self.test_dir, "cat.txt"), "w") as f:
            f.write("   \n")

        stats = inspect_training_dataset_folder(self.test_dir)
        self.assertEqual(stats["image_count"], 2)
        self.assertEqual(stats["captioned_count"], 1)
        self.assertEqual(stats["empty_caption_count"], 1)
        self.assertEqual(stats["missing_caption_count"], 0)


if __name__ == "__main__":
    unittest.main()
