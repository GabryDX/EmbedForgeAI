import cv2
import numpy as np
from typing import Optional, Tuple, List
from PIL import Image
from .image_utils import read_images_from_folder, save_images_to_folder, square_crop, square_crop_max_space


class BodyFaceCropper:
    def __init__(self, crop_type: str = 'both'):
        """
        Initialize the BodyFaceCropper.
        Args:
            crop_type (str): Type of crop to perform. Options are 'square', 'maxspace', or 'both'.
        """
        self.crop_type = crop_type

    @staticmethod
    def detect_body_face(image: Image.Image) -> Optional[Tuple[int, int, int, int, str]]:
        """
        Detect a body or face in a PIL image using OpenCV Haar cascades.
        Args:
            image (Image.Image): Input image.
        Returns:
            Optional[Tuple[int, int, int, int, str]]: (x, y, w, h, type) if detected, where type is 'body' or 'face'; otherwise None.
        """
        image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)
        body_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_fullbody.xml')
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        bodies = body_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        if len(bodies) > 0:
            x, y, w, h = bodies[0]
            return x, y, w, h, "body"
        elif len(faces) > 0:
            x, y, w, h = faces[0]
            return x, y, w, h, "face"
        else:
            return None

    def process_pil_image(self, img: Image.Image, fname: str) -> List[Tuple[str, Image.Image]]:
        """
        Detect a body or face in the image, crop according to the selected crop_type, and return a list of (filename, PIL.Image) tuples for saving.
        Args:
            img (Image.Image): Input image.
            fname (str): Original filename (used for output naming).
        Returns:
            List[Tuple[str, Image.Image]]: List of (output filename, cropped image) tuples. Empty if nothing detected.
        """
        det = self.detect_body_face(img)
        name, ext = fname.rsplit('.', 1)
        ext = '.' + ext
        if det is None:
            print(f"No body or face detected in {fname}. Skipping.")
            return []
        x, y, w, h, det_type = det
        print(f"{det_type.capitalize()} detected in {fname}")
        crops = []
        if self.crop_type in ('square', 'both'):
            crop = square_crop(img, x, y, w, h)
            crops.append((f"{name}_square_crop{ext}", crop))
        if self.crop_type in ('maxspace', 'both'):
            crop_max = square_crop_max_space(img, x, y, w, h)
            crops.append((f"{name}_square_crop_max{ext}", crop_max))
        return crops

    def process_images(self, images: List[Tuple[str, Image.Image]]) -> List[Tuple[str, Image.Image]]:
        """
        Process a list of images, detecting and cropping bodies/faces as configured.
        Args:
            images (List[Tuple[str, Image.Image]]): List of (filename, PIL.Image) tuples.
        Returns:
            List[Tuple[str, Image.Image]]: List of (output filename, cropped image) tuples for all processed images.
        """
        out_images = []
        for fname, img in images:
            out_images.extend(self.process_pil_image(img, fname))
        return out_images

    def run(self, input_path: str) -> None:
        """
        Main entry point: loads images from a file or folder, processes them, and saves the cropped outputs.
        Args:
            input_path (str): Path to an image file or a folder containing images.
        Side effects:
            Saves cropped images to disk in a new folder or alongside the original file.
        """
        import os
        if os.path.isdir(input_path):
            images = read_images_from_folder(input_path)
            out_images = self.process_images(images)
            if out_images:
                save_images_to_folder(out_images, input_path + "_crop")
        elif os.path.isfile(input_path):
            img = Image.open(input_path)
            fname = os.path.basename(input_path)
            out_images = self.process_images([(fname, img)])
            if out_images:
                save_images_to_folder(out_images, os.path.dirname(input_path))
        else:
            print("Input must be an image file or a folder containing image files.")


if __name__ == '__main__':
    # Command-line interface for cropping faces or bodies in images.
    import argparse
    parser = argparse.ArgumentParser(description="Detect and crop faces or bodies in images using square or max-space cropping.")
    parser.add_argument('input', help="Input image file or folder")
    parser.add_argument('--crop-type', choices=['square', 'maxspace', 'both'], default='both',
                        help="Crop type: 'square' for bounding box, 'maxspace' for largest possible square, or 'both' (default: both)")
    args = parser.parse_args()
    cropper = BodyFaceCropper(crop_type=args.crop_type)
    cropper.run(args.input)
