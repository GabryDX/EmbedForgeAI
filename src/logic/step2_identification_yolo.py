import cv2
import numpy as np
from PIL import Image
import dlib
import os
from typing import Optional, Tuple, List
from ultralytics import YOLO
try:
    from .image_utils import (
        is_image_file,
        read_images_from_folder,
        save_images_to_folder,
        square_crop,
        square_crop_expand,
        square_crop_max_space,
    )
except (ImportError, ValueError):
    from src.logic.image_utils import (
        is_image_file,
        read_images_from_folder,
        save_images_to_folder,
        square_crop,
        square_crop_expand,
        square_crop_max_space,
    )



class YoloFaceBodyCropper:
    def __init__(
        self,
        model_body: str = 'yolov8n',
        model_face: str = 'dlib',
        detection_target: str = 'body_or_face',
        expand_ratio: float = 1.4,
    ):
        self.model_body = model_body
        self.model_face = model_face.lower()
        self.detection_target = detection_target.lower()
        self.expand_ratio = float(expand_ratio)

        if self.detection_target not in ['body_or_face', 'face_only']:
            raise ValueError("detection_target must be 'body_or_face' or 'face_only'")

        if self.expand_ratio < 1.0:
            raise ValueError("expand_ratio must be >= 1.0")

        # Only load person model if body detection is enabled
        self.person_model = None
        models_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            'models', 'step2'
        )

        body_name = self.model_body[:-3] if self.model_body.endswith('.pt') else self.model_body
        face_name = self.model_face[:-3] if self.model_face.endswith('.pt') else self.model_face

        if self.detection_target == 'body_or_face':
            body_local_path = os.path.join(models_dir, f'{body_name}.pt')
            body_target = body_local_path if os.path.exists(body_local_path) else f'{body_name}.pt'
            self.person_model = YOLO(body_target)

        if self.model_face == 'dlib':
            self.face_detector_type = 'dlib'
            self.face_detector = dlib.get_frontal_face_detector()
            self.face_model = None
        elif self.model_face == 'mtcnn':
            from mtcnn import MTCNN
            self.face_detector_type = 'mtcnn'
            self.face_detector = MTCNN()
            self.face_model = None
        else:
            self.face_detector_type = 'yolo'
            face_local_path = os.path.join(models_dir, f'{face_name}.pt')
            face_target = face_local_path if os.path.exists(face_local_path) else f'{face_name}.pt'
            self.face_model = YOLO(face_target)
            self.face_detector = None

    def detect_person(self, pil_image: Image.Image) -> Optional[Tuple[int, int, int, int]]:
        if self.person_model is None:
            return None

        image = np.array(pil_image.convert('RGB'))
        results = self.person_model.predict(image, conf=0.4)
        for r in results:
            for box in r.boxes:
                if int(box.cls[0]) == 0:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    w = x2 - x1
                    h = y2 - y1
                    return x1, y1, w, h
        return None

    def detect_face_dlib(self, pil_image: Image.Image) -> Optional[Tuple[int, int, int, int]]:
        image = np.array(pil_image.convert('RGB'))
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        faces = self.face_detector(gray)
        for rect in faces:
            x, y, w, h = rect.left(), rect.top(), rect.width(), rect.height()
            return x, y, w, h
        return None

    def detect_face_mtcnn(self, pil_image: Image.Image) -> Optional[Tuple[int, int, int, int]]:
        rgb_img = np.array(pil_image.convert('RGB'))
        results = self.face_detector.detect_faces(rgb_img)
        if results:
            x, y, w, h = results[0]['box']
            return x, y, w, h
        return None

    def detect_face_yolo(self, pil_image: Image.Image) -> Optional[Tuple[int, int, int, int]]:
        image = np.array(pil_image.convert('RGB'))
        results = self.face_model.predict(image, conf=0.4)
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                w = x2 - x1
                h = y2 - y1
                return x1, y1, w, h
        return None

    def detect_face(self, pil_image: Image.Image) -> Optional[Tuple[int, int, int, int]]:
        if self.face_detector_type == 'dlib':
            return self.detect_face_dlib(pil_image)
        elif self.face_detector_type == 'mtcnn':
            return self.detect_face_mtcnn(pil_image)
        elif self.face_detector_type == 'yolo':
            return self.detect_face_yolo(pil_image)
        else:
            print(f"Unknown face detector type: {self.face_detector_type}")
            return None

    def process_pil_image(self, pil_image: Image.Image, basename: str, crop_type: str = 'square') -> List[Tuple[str, Image.Image]]:
        name, ext = os.path.splitext(basename)
        detection = None

        if self.detection_target == 'body_or_face':
            detection = self.detect_person(pil_image)
            if detection:
                print(f"Person detected in {basename}")

        if detection is None:
            detection = self.detect_face(pil_image)
            if detection:
                print(f"Face detected in {basename}")

        if detection is None:
            print(f"No valid detection in {basename}. Skipping.")
            return []

        x, y, w, h = detection

        crops: List[Tuple[str, Image.Image]] = []
        if crop_type == 'square':
            crops.append((f"{name}_square_crop{ext}", square_crop(pil_image, x, y, w, h)))
        elif crop_type == 'square_expand':
            crops.append((
                f"{name}_square_crop_expand{ext}",
                square_crop_expand(pil_image, x, y, w, h, expand_ratio=self.expand_ratio)
            ))
        elif crop_type == 'maxspace':
            crops.append((f"{name}_square_crop_max{ext}", square_crop_max_space(pil_image, x, y, w, h)))
        else:
            raise ValueError("crop_type must be 'square', 'square_expand', or 'maxspace'")

        return crops

    def process_images(self, images: List[Tuple[str, Image.Image]], crop_type: str = 'square') -> List[Tuple[str, Image.Image]]:
        """
        Process a list of images and return a list of cropped images.
        Args:
            images: List of (filename, PIL.Image) tuples.
            crop_type: Crop type to use ('square', 'square_expand', or 'maxspace').
        Returns:
            List of (output_filename, cropped PIL.Image) tuples.
        """
        results: List[Tuple[str, Image.Image]] = []
        for fname, pil_img in images:
            crops = self.process_pil_image(pil_img, fname, crop_type=crop_type)
            results.extend(crops)
        return results

    def process(self, input_path: str, crop_type: str = 'square', output_folder: Optional[str] = None) -> None:
        """
        Read images from input_path, process them, and save cropped images to output_folder.
        """
        if os.path.isdir(input_path):
            images = read_images_from_folder(input_path)
        elif os.path.isfile(input_path) and is_image_file(input_path):
            with Image.open(input_path) as img:
                img.load()
                images = [(os.path.basename(input_path), img.copy())]
        else:
            print("Input must be an image file or a folder containing image files.")
            return

        results = self.process_images(images, crop_type=crop_type)

        if output_folder is None:
            if os.path.isdir(input_path):
                output_folder = os.path.abspath(input_path) + "_crops"
            else:
                output_folder = os.path.dirname(os.path.abspath(input_path)) + "_crops"

        save_images_to_folder(results, output_folder)


def main_pil(
    input_path: str,
    crop_type: str = 'square',
    model_body: str = 'yolov8n',
    model_face: str = 'dlib',
    output_folder: Optional[str] = None,
    detection_target: str = 'body_or_face',
    expand_ratio: float = 1.4,
) -> None:
    cropper = YoloFaceBodyCropper(
        model_body=model_body,
        model_face=model_face,
        detection_target=detection_target,
        expand_ratio=expand_ratio,
    )
    cropper.process(input_path, crop_type=crop_type, output_folder=output_folder)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description="Square crop faces or bodies in images (YOLO & Dlib/MTCNN/YOLO-face) using PIL and image_utils."
    )
    parser.add_argument('input', help="Input image file or folder")
    parser.add_argument(
        '--crop-type',
        choices=['square', 'square_expand', 'maxspace'],
        default='square',
        help="Choose crop type: 'square', 'square_expand', or 'maxspace' (default: square)"
    )
    parser.add_argument(
        '--expand-ratio',
        type=float,
        default=1.4,
        help="Expansion ratio for square_expand (default: 1.4)"
    )
    parser.add_argument('--model-body', default='yolov8n',
                        help="YOLO model variant for body detection (default: yolov8n)")
    parser.add_argument('--model-face', default='dlib',
                        help="Face detection model: 'dlib', 'mtcnn', or a YOLO model name (e.g., yolov8n-face)")
    parser.add_argument('--detection-target', choices=['body_or_face', 'face_only'], default='body_or_face',
                        help="Detection mode: 'body_or_face' to try body first then face, or 'face_only' to ignore body detection")
    parser.add_argument('--output-folder', default=None,
                        help="Output folder for cropped images (default: input_crops)")
    args = parser.parse_args()

    main_pil(
        args.input,
        crop_type=args.crop_type,
        model_body=args.model_body,
        model_face=args.model_face,
        output_folder=args.output_folder,
        detection_target=args.detection_target,
        expand_ratio=args.expand_ratio,
    )
