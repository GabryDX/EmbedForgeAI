
from .image_utils import read_images_from_folder, save_images_to_folder


class DataPreparationPipeline:
    """
    Flexible and extensible data preparation pipeline for image datasets.
    Steps:
        1. Square padding
        2. Body/face cropping
        3. Normalization
        4. Caption generation

    Step 2 supports selecting detection mode:
        - 'body_or_face'
        - 'face_only'

    Step 4 supports optional face-only caption generation.
    """

    def __init__(
        self,
        step2_variant: str = "simple",
        step2_crop_type: str = "square",
        step2_model_body: str = "yolov8n",
        step2_model_face: str = "dlib",
        step2_detection_target: str = "body_or_face",
        step3_size: int = 512,
        step4_mode: str = "concise",
        step4_model: str = "blip-base",
        step4_max_image_size: int = 1024,
        step4_face_only: bool = False,
        step4_face_expand: float = 0.35,
    ):
        from src.logic import (
            step1_square_padding,
            step3_normalize,
            step4_create_captions,
        )

        if step2_detection_target not in ["body_or_face", "face_only"]:
            raise ValueError("step2_detection_target must be 'body_or_face' or 'face_only'")

        if step2_variant == "simple":
            from src.logic import step2_identification_simple as step2_script
            step2_cropper = step2_script.BodyFaceCropper(
                crop_type=step2_crop_type,
                detection_target=step2_detection_target,
            )
            step2_kwargs = {}
        elif step2_variant == "yolo":
            from src.logic import step2_identification_yolo as step2_script
            step2_cropper = step2_script.YoloFaceBodyCropper(
                model_body=step2_model_body,
                model_face=step2_model_face,
                detection_target=step2_detection_target,
            )
            step2_kwargs = {"crop_type": step2_crop_type}
        else:
            raise ValueError(f"Unknown step2_variant: {step2_variant}")

        self.steps = [
            (1, "Square Padding", step1_square_padding.ImagePadder().pad_images_to_square, {}),
            (2, "Body/Face Cropping", step2_cropper.process_images, step2_kwargs),
            (3, "Normalization", step3_normalize.ImageNormalizer(size=step3_size).process_images, {}),
            (
                4,
                "Caption Generation",
                step4_create_captions.generate_captions,
                {
                    "mode": step4_mode,
                    "model_name": step4_model,
                    "max_image_size": step4_max_image_size,
                    "face_only": step4_face_only,
                    "face_expand": step4_face_expand,
                },
            ),
        ]

    def run(self, input_path: str, output_path: str, steps_to_run: list[int] = None):
        """
        Run specified steps in order.

        Args:
            input_path: Path to input images folder.
            output_path: Path to save processed images.
            steps_to_run: List of step numbers to execute (e.g., [1, 2, 4]).
                          If None, runs all steps.
        """
        images = read_images_from_folder(folder=input_path)
        tmp_images = images

        if steps_to_run is None:
            steps_to_run = [step[0] for step in self.steps]

        for step_num, step_name, step_func, step_kwargs in self.steps:
            if step_num not in steps_to_run:
                continue

            print(f"Executing step {step_num}: {step_name}...")

            # Step 4 (captioning) expects folder path, not image list
            if step_num == 4:
                # Save intermediate images before captioning
                save_images_to_folder(tmp_images, output_path)
                step_func(output_path, **step_kwargs)
                # After captioning, reload images (captions are saved as .txt files)
                tmp_images = read_images_from_folder(folder=output_path)
            else:
                if step_kwargs:
                    tmp_images = step_func(tmp_images, **step_kwargs)
                else:
                    tmp_images = step_func(tmp_images)

        # Only save final images if step 4 (captioning) was NOT run
        if 4 not in steps_to_run:
            save_images_to_folder(tmp_images, output_path)

    def run_range(self, input_path: str, output_path: str, start: int, end: int):
        """
        Run steps from start to end (inclusive).

        Args:
            input_path: Path to input images folder.
            output_path: Path to save processed images.
            start: First step number (inclusive).
            end: Last step number (inclusive).
        """
        self.run(input_path, output_path, steps_to_run=list(range(start, end + 1)))


# Example usage:
if __name__ == "__main__":
    # Choose which step2 variant to use: 'simple' or 'yolo'
    step2_variant = "yolo"  # Change as needed

    pipeline = DataPreparationPipeline(
        step2_variant=step2_variant,
        step2_crop_type="square",
        step2_model_body="yolov8n",
        step2_model_face="dlib",
        step2_detection_target="face_only",  # or "body_or_face"
        step4_face_only=True,                # Enable face-only captioning
        step4_face_expand=0.35               # Optional crop expansion around face
    )

    # Example: Run all steps
    # pipeline.run(input_path="input_images", output_path="output_images")

    # Example: Run specific steps
    # pipeline.run(input_path="input_images", output_path="output_images", steps_to_run=[1, 3])

    # Example: Run a range
    # pipeline.run_range(input_path="input_images", output_path="output_images", start=2, end=4)
