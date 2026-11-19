import tempfile
import unittest
from pathlib import Path
from PIL import Image

from src.ui.ui_caption_editor import DatasetCaptionManager


class TestDatasetCaptionManager(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dataset_dir = Path(self.temp_dir.name)

        # Create 3 test images and 2 companion captions
        im1 = Image.new("RGB", (256, 256), color="red")
        im1.save(self.dataset_dir / "img_01.png")
        (self.dataset_dir / "img_01.txt").write_text("a red square photo", encoding="utf-8")

        im2 = Image.new("RGB", (512, 512), color="blue")
        im2.save(self.dataset_dir / "img_02.jpg")
        (self.dataset_dir / "img_02.txt").write_text("a blue portrait <hero>", encoding="utf-8")

        im3 = Image.new("RGB", (128, 128), color="green")
        im3.save(self.dataset_dir / "img_03.png")
        # img_03 has no companion caption yet

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_refresh_and_len(self):
        manager = DatasetCaptionManager(self.dataset_dir)
        self.assertEqual(len(manager), 3)

    def test_get_item(self):
        manager = DatasetCaptionManager(self.dataset_dir)
        item0 = manager.get_item(0)
        self.assertIsNotNone(item0)
        self.assertEqual(item0["filename"], "img_01.png")
        self.assertEqual(item0["caption"], "a red square photo")
        self.assertTrue(item0["caption_exists"])
        self.assertEqual(item0["width"], 256)
        self.assertEqual(item0["height"], 256)

        # img_03 has no caption yet
        item2 = manager.get_item(2)
        self.assertEqual(item2["filename"], "img_03.png")
        self.assertEqual(item2["caption"], "")
        self.assertFalse(item2["caption_exists"])

    def test_save_caption(self):
        manager = DatasetCaptionManager(self.dataset_dir)
        # Save caption for img_03
        ok = manager.save_caption(2, "a green box <hero>")
        self.assertTrue(ok)
        self.assertTrue((self.dataset_dir / "img_03.txt").exists())
        self.assertEqual(
            (self.dataset_dir / "img_03.txt").read_text(encoding="utf-8"),
            "a green box <hero>",
        )

        # Update caption for img_01
        ok = manager.save_caption(0, "updated caption text")
        self.assertTrue(ok)
        item0 = manager.get_item(0)
        self.assertEqual(item0["caption"], "updated caption text")

    def test_delete_item(self):
        manager = DatasetCaptionManager(self.dataset_dir)
        self.assertEqual(len(manager), 3)

        # Delete img_01
        ok = manager.delete_item(0)
        self.assertTrue(ok)
        self.assertEqual(len(manager), 2)
        self.assertFalse((self.dataset_dir / "img_01.png").exists())
        self.assertFalse((self.dataset_dir / "img_01.txt").exists())

    def test_search(self):
        manager = DatasetCaptionManager(self.dataset_dir)
        # Search by token in caption
        matches = manager.search("<hero>")
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0], 1)

        # Search by filename
        matches = manager.search("img_03")
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0], 2)


if __name__ == "__main__":
    unittest.main()
