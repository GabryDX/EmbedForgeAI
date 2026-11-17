import unittest
import tempfile
import os
from PIL import Image
from src.logic.image_utils import (
    is_image_file,
    read_images_from_folder,
    save_images_to_folder,
    square_crop,
    square_crop_expand,
)


class TestImageUtils(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_is_image_file(self):
        # Non-existent file
        self.assertFalse(is_image_file("non_existent_file.png"))

        # Text file with image extension
        fake_img = os.path.join(self.temp_dir.name, "fake.png")
        with open(fake_img, "w") as f:
            f.write("not a real png")
        self.assertFalse(is_image_file(fake_img))

        # Real image file
        real_img = os.path.join(self.temp_dir.name, "real.png")
        img = Image.new("RGB", (64, 64), color="blue")
        img.save(real_img)
        self.assertTrue(is_image_file(real_img))

    def test_read_and_save_images(self):
        # Create 2 test images
        img1 = Image.new("RGB", (32, 32), color="red")
        img2 = Image.new("RGB", (48, 48), color="green")
        img1.save(os.path.join(self.temp_dir.name, "a.jpg"))
        img2.save(os.path.join(self.temp_dir.name, "b.png"))

        loaded = read_images_from_folder(self.temp_dir.name)
        self.assertEqual(len(loaded), 2)
        filenames = [f for f, _ in loaded]
        self.assertEqual(filenames, ["a.jpg", "b.png"])

        out_dir = os.path.join(self.temp_dir.name, "out")
        save_images_to_folder(loaded, out_dir)
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "a.jpg")))
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "b.png")))

    def test_square_crop_zero_or_negative_dim(self):
        img = Image.new("RGB", (200, 100), color="white")
        # If w=0, h=0, crop should fallback gracefully to min(width, height)
        crop = square_crop(img, x=50, y=50, w=0, h=0)
        self.assertEqual(crop.width, crop.height)
        self.assertEqual(crop.width, 100)

        crop_exp = square_crop_expand(img, x=50, y=50, w=0, h=0, expand_ratio=1.2)
        self.assertEqual(crop_exp.width, crop_exp.height)
        self.assertEqual(crop_exp.width, 100)

    def test_is_image_file_dimension_limit(self):
        real_img = os.path.join(self.temp_dir.name, "small.png")
        img = Image.new("RGB", (64, 64), color="blue")
        img.save(real_img)
        # Passes with standard limit
        self.assertTrue(is_image_file(real_img, max_dimension=100))
        # Fails when dimensions exceed max_dimension
        self.assertFalse(is_image_file(real_img, max_dimension=32))

    def test_save_images_path_traversal_protection(self):
        img = Image.new("RGB", (32, 32), color="red")
        out_dir = os.path.join(self.temp_dir.name, "safe_out")
        # Attempt path traversal in filename
        malicious_images = [("../../../escaped.png", img)]
        save_images_to_folder(malicious_images, out_dir)

        # File must be stored strictly inside safe_out as escaped.png
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "escaped.png")))
        self.assertFalse(os.path.isfile(os.path.join(self.temp_dir.name, "escaped.png")))


if __name__ == "__main__":
    unittest.main()
