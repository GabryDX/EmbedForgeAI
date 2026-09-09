import os
import sys
from typing import List, Tuple
from PIL import Image
try:
    from .image_utils import is_image_file, read_images_from_folder, save_images_to_folder
except (ImportError, ValueError):
    from src.logic.image_utils import is_image_file, read_images_from_folder, save_images_to_folder


class ImageNormalizer:
    """
    A class for normalizing images by resizing and squaring them to a specified size.
    """
    def __init__(self, size: int) -> None:
        """
        Initialize the ImageNormalizer with a target size.
        Args:
            size (int): The target size for the output images (must be 512 or 768).
        Raises:
            ValueError: If size is not 512 or 768.
        """
        if size not in [512, 768]:
            raise ValueError("Size must be 512 or 768")
        self.size: int = size

    def resize_and_square_image(self, img: Image.Image) -> Image.Image:
        """
        Resize and pad an image to make it square, then resize to the target size.
        Args:
            img (Image.Image): The input image.
        Returns:
            Image.Image: The squared and resized image.
        """
        x, y = img.size
        max_side = max(x, y)
        new_img = Image.new('RGB', (max_side, max_side), (0, 0, 0))
        new_img.paste(img, ((max_side - x) // 2, (max_side - y) // 2))
        return new_img.resize((self.size, self.size), Image.LANCZOS)

    def process_file(self, file_path: str) -> None:
        """
        Process a single image file: resize and square it, then save with a new name.
        Args:
            file_path (str): Path to the image file.
        """
        if not is_image_file(file_path):
            print(f"Skipping non-image: {file_path}")
            return
        with Image.open(file_path) as img:
            new_img = self.resize_and_square_image(img)
            base, ext = os.path.splitext(file_path)
            new_file = f"{base}_squared_{self.size}{ext}"
            new_img.save(new_file)
            print(f"Saved: {new_file}")

    def process_images(self, images: List[Tuple[str, Image.Image]]) -> List[Tuple[str, Image.Image]]:
        """
        Process a list of images: resize and square each, and return the processed images with updated filenames.
        Args:
            images (List[Tuple[str, Image.Image]]): List of (filename, image) tuples.
        Returns:
            List[Tuple[str, Image.Image]]: List of (new filename, processed image) tuples.
        """
        processed_images: List[Tuple[str, Image.Image]] = []
        for fname, img in images:
            new_img = self.resize_and_square_image(img)
            base, ext = os.path.splitext(fname)
            out_fname = f"{base}_squared_{self.size}{ext}"
            processed_images.append((out_fname, new_img))
        return processed_images

    def process_folder(self, folder_path: str) -> None:
        """
        Read all images from a folder, process them, and save the results to an output folder.
        Args:
            folder_path (str): Path to the input folder containing images.
        """
        parent_dir: str = os.path.dirname(os.path.abspath(folder_path))
        folder_basename: str = os.path.basename(os.path.normpath(folder_path))
        out_folder: str = os.path.join(parent_dir, f"{folder_basename}_squared_{self.size}")
        images: List[Tuple[str, Image.Image]] = read_images_from_folder(folder_path)
        processed_images: List[Tuple[str, Image.Image]] = self.process_images(images)
        save_images_to_folder(processed_images, out_folder)


def main() -> None:
    """
    Entry point for command-line usage. Processes a file or folder based on arguments.
    Usage: python script.py <file_or_folder> <size: 512 or 768>
    """
    if len(sys.argv) < 3:
        print("Usage: python script.py <file_or_folder> <size: 512 or 768>")
        return
    path: str = sys.argv[1]
    size: int = int(sys.argv[2])
    try:
        normalizer = ImageNormalizer(size)
    except ValueError as e:
        print(e)
        return
    if os.path.isfile(path):
        normalizer.process_file(path)
    elif os.path.isdir(path):
        normalizer.process_folder(path)
    else:
        print(f"Path not found: {path}")


if __name__ == '__main__':
    main()
