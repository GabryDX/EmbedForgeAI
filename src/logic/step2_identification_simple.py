import cv2
import numpy as np
from typing import Optional, Tuple, List
from PIL import Image
try:
    from .image_utils import (
        read_images_from_folder,
        save_images_to_folder,
        square_crop,
        square_crop_expand,
        square_crop_max_space,
    )
except (ImportError, ValueError):
    from src.logic.image_utils import (
        read_images_from_folder,
        save_images_to_folder,
        square_crop,
        square_crop_expand,
        square_crop_max_space,
    )



class BodyFaceCropper:
    def __init__(
        self,
        crop_type: str = 'square',
        detection_target: str = 'body_or_face',
        expand_ratio: float = 1.4,
    ):
        """
        Initialize the BodyFaceCropper.

        Args:
            crop_type (str): Type of crop to perform.
                Options are 'square', 'square_expand', or 'maxspace'.
            detection_target (str): Detection mode. Options:
                - 'body_or_face': try body first, then face
                - 'face_only': skip body detection and detect face only
        """
        self.crop_type = crop_type
        self.detection_target = detection_target.lower()
        self.expand_ratio = float(expand_ratio)

        if self.crop_type not in ('square', 'square_expand', 'maxspace'):
            raise ValueError("crop_type must be 'square', 'square_expand', or 'maxspace'")

        if self.detection_target not in ('body_or_face', 'face_only'):
            raise ValueError("detection_target must be 'body_or_face' or 'face_only'")

        if self.expand_ratio < 1.0:
            raise ValueError("expand_ratio must be >= 1.0")

    @staticmethod
    def detect_body_face(
        image: Image.Image,
        detection_target: str = 'body_or_face'
    ) -> Optional[Tuple[int, int, int, int, str]]:
        """
        Detect a body or face in a PIL image using OpenCV Haar cascades.

        Args:
            image (Image.Image): Input image.
            detection_target (str): Detection mode:
                - 'body_or_face': try body first, then face
                - 'face_only': detect face only

        Returns:
            Optional[Tuple[int, int, int, int, str]]:
                (x, y, w, h, type) if detected, where type is 'body' or 'face'; otherwise None.
        """
        rgb_image = image.convert("RGB")
        image_cv = cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)

        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

        # Only try body detection if mode is 'body_or_face'
        if detection_target == 'body_or_face':
            body_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_fullbody.xml'
            )
            bodies = body_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3)
            if len(bodies) > 0:
                x, y, w, h = bodies[0]
                return x, y, w, h, "body"

        # Run face detection in both modes
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        if len(faces) > 0:
            x, y, w, h = faces[0]
            return x, y, w, h, "face"

        return None

    def process_pil_image(self, img: Image.Image, fname: str) -> List[Tuple[str, Image.Image]]:
        """
        Detect a body or face in the image, crop according to the selected crop_type,
        and return a list of (filename, PIL.Image) tuples for saving.

        Args:
            img (Image.Image): Input image.
            fname (str): Original filename (used for output naming).

        Returns:
            List[Tuple[str, Image.Image]]: List of (output filename, cropped image) tuples.
                Empty if nothing detected.
        """
        det = self.detect_body_face(img, detection_target=self.detection_target)

        name, ext = fname.rsplit('.', 1)
        ext = '.' + ext

        if det is None:
            if self.detection_target == 'face_only':
                print(f"No face detected in {fname}. Skipping.")
            else:
                print(f"No body or face detected in {fname}. Skipping.")
            return []

        x, y, w, h, det_type = det
        print(f"{det_type.capitalize()} detected in {fname}")

        crops = []
        if self.crop_type == 'square':
            crop = square_crop(img, x, y, w, h)
            crops.append((f"{name}_square_crop{ext}", crop))
        elif self.crop_type == 'square_expand':
            crop = square_crop_expand(img, x, y, w, h, expand_ratio=self.expand_ratio)
            crops.append((f"{name}_square_crop_expand{ext}", crop))
        elif self.crop_type == 'maxspace':
            crop_max = square_crop_max_space(img, x, y, w, h)
            crops.append((f"{name}_square_crop_max{ext}", crop_max))

        return crops

    def process_images(self, images: List[Tuple[str, Image.Image]]) -> List[Tuple[str, Image.Image]]:
        """
        Process a list of images, detecting and cropping bodies/faces as configured.

        Args:
            images (List[Tuple[str, Image.Image]]): List of (filename, PIL.Image) tuples.

        Returns:
            List[Tuple[str, Image.Image]]: List of (output filename, cropped image) tuples
                for all processed images.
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
            with Image.open(input_path) as img:
                img.load()
                fname = os.path.basename(input_path)
                out_images = self.process_images([(fname, img.copy())])
            if out_images:
                save_images_to_folder(out_images, os.path.dirname(input_path))
        else:
            print("Input must be an image file or a folder containing image files.")


if __name__ == '__main__':
    # Command-line interface for cropping faces or bodies in images.
    import argparse

    parser = argparse.ArgumentParser(
        description="Detect and crop faces or bodies in images using square, expanded square, or max-space cropping."
    )
    parser.add_argument('input', help="Input image file or folder")
    parser.add_argument(
        '--crop-type',
        choices=['square', 'square_expand', 'maxspace'],
        default='square',
        help="Crop type: 'square' for tight square crop, 'square_expand' for a moderately expanded crop, or 'maxspace' for the largest possible centered square"
    )
    parser.add_argument(
        '--expand-ratio',
        type=float,
        default=1.4,
        help="Expansion ratio for square_expand (default: 1.4)"
    )
    parser.add_argument(
        '--detection-target',
        choices=['body_or_face', 'face_only'],
        default='body_or_face',
        help="Detection mode: 'body_or_face' to try body first then face, or 'face_only' to ignore body detection"
    )

    args = parser.parse_args()
    cropper = BodyFaceCropper(
        crop_type=args.crop_type,
        detection_target=args.detection_target,
        expand_ratio=args.expand_ratio,
    )
    cropper.run(args.input)
