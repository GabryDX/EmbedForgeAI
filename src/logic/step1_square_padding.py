import os
import sys

from PIL import Image

from typing import List, Tuple
try:
    from .image_utils import read_images_from_folder, save_images_to_folder
except (ImportError, ValueError):
    from src.logic.image_utils import read_images_from_folder, save_images_to_folder



class ImagePadder:
    @staticmethod
    def pad_to_square(img: Image.Image) -> Image.Image:
        """
        Pad an image to a square by adding borders.
        Transparent background for PNG (RGBA/LA), white for others.
        Args:
            img (Image.Image): Input image.
        Returns:
            Image.Image: Padded square image.
        """
        width, height = img.size

        # Early return if already square
        if width == height:
            return img
        
        size = max(width, height)
        
        # Choose background: transparent for alpha modes, white otherwise
        if img.mode in ('RGBA', 'LA'):
            background = (0, 0, 0, 0)
        else:
            background = (255, 255, 255)
        new_img = Image.new(img.mode, (size, size), background)
        # Center the original image on the new square canvas
        new_img.paste(img, ((size - width) // 2, (size - height) // 2))
        return new_img

    @staticmethod
    def process_image_file(img: Image.Image, dest_path: str) -> None:
        """
        Pad a single image to square and save it.
        Args:
            img (Image.Image): Input image.
            dest_path (str): Output file path.
        """
        padded_img = ImagePadder.pad_to_square(img)
        padded_img.save(dest_path)
        print(f"Padded image saved to: {dest_path}")

    @staticmethod
    def pad_images_to_square(images: List[Tuple[str, Image.Image]]) -> List[Tuple[str, Image.Image]]:
        """
        Pad a list of images to square and save them to a folder.
        Args:
            images (List[Tuple[str, Image.Image]]): List of (filename, PIL.Image) tuples.
        Returns:
            List[Tuple[str, Image.Image]]: List of (output filename, cropped image) tuples for all processed images.
        """
        # Use list comprehension for efficiency
        out_images = [
            (fname, ImagePadder.pad_to_square(img))
            for fname, img in images
        ]
        return out_images
    
    @staticmethod
    def process_folder(images: List[Tuple[str, Image.Image]], out_folder: str) -> None:
        """
        Pad a list of images to square and save them to a folder.
        Args:
            images (List[Tuple[str, Image.Image]]): List of (filename, PIL.Image) tuples.
            out_folder (str): Output folder path.
        """
        # Use list comprehension for efficiency
        padded_images = ImagePadder.pad_images_to_square(images)
        save_images_to_folder(padded_images, out_folder)


def main(path: str) -> None:
    """
    Main entry point for padding images or all images in a folder to square.
    Args:
        path (str): Path to image file or folder.
    """
    if not os.path.exists(path):
        print("File or folder does not exist.")
        return

    if os.path.isfile(path):
        # Process a single image file
        parent, fname = os.path.split(path)
        root, ext = os.path.splitext(fname)
        out_path = os.path.join(parent, f"{root}_squared{ext}")
        try:
            img = Image.open(path)
            ImagePadder.process_image_file(img, out_path)
        except Exception as e:
            print(f"Skipping {path}: {e}")
    elif os.path.isdir(path):
        # Process all images in a folder
        parent, root = os.path.split(path.rstrip(os.sep))
        out_folder = os.path.join(parent, f"{root}_squared")
        images = read_images_from_folder(path)
        ImagePadder.process_folder(images, out_folder)
    else:
        print("Path is neither a file nor a folder.")


# Command-line interface
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} <image_file_or_folder>")
    else:
        main(sys.argv[1])
