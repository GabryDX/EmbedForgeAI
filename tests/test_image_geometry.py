import unittest
from PIL import Image
from src.logic.image_utils import square_crop, square_crop_expand, square_crop_max_space
from src.logic.step3_normalize import ImageNormalizer


class TestImageGeometry(unittest.TestCase):
    def setUp(self):
        # Create a test rectangular image (800x600)
        self.img = Image.new("RGB", (800, 600), color=(100, 150, 200))

    def test_square_crop_standard(self):
        # Center bounding box
        crop = square_crop(self.img, x=300, y=200, w=100, h=100)
        self.assertEqual(crop.width, crop.height)
        self.assertEqual(crop.width, 100)

    def test_square_crop_right_boundary(self):
        # Bounding box near right edge (x=750, w=100 would exceed width 800)
        crop = square_crop(self.img, x=750, y=200, w=100, h=80)
        self.assertEqual(crop.width, crop.height, "Crop near right edge must remain strictly square")
        self.assertEqual(crop.width, 100)

    def test_square_crop_bottom_boundary(self):
        # Bounding box near bottom edge
        crop = square_crop(self.img, x=200, y=550, w=80, h=100)
        self.assertEqual(crop.width, crop.height, "Crop near bottom edge must remain strictly square")
        self.assertEqual(crop.width, 100)

    def test_square_crop_corner(self):
        # Bounding box right at corner (0, 0)
        crop = square_crop(self.img, x=0, y=0, w=120, h=120)
        self.assertEqual(crop.width, crop.height)
        self.assertEqual(crop.width, 120)

    def test_square_crop_expand_aspect_ratio(self):
        # Expanded crop near edge
        crop = square_crop_expand(self.img, x=700, y=100, w=80, h=80, expand_ratio=1.5)
        self.assertEqual(crop.width, crop.height, "Expanded crop must remain strictly square")

    def test_square_crop_max_space_aspect_ratio(self):
        crop = square_crop_max_space(self.img, x=400, y=300, w=50, h=50)
        self.assertEqual(crop.width, crop.height, "Max space crop must remain strictly square")

    def test_normalizer_resolutions(self):
        normalizer_512 = ImageNormalizer(512)
        out_512 = normalizer_512.resize_and_square_image(self.img)
        self.assertEqual(out_512.size, (512, 512))

        normalizer_1024 = ImageNormalizer(1024)
        out_1024 = normalizer_1024.resize_and_square_image(self.img)
        self.assertEqual(out_1024.size, (1024, 1024))


if __name__ == "__main__":
    unittest.main()
