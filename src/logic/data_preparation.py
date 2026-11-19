from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence, Callable

from PIL import Image
from .image_utils import is_image_file, read_images_from_folder, save_images_to_folder


class DataPreparationPipeline:
    """
    Flexible and extensible data preparation pipeline for image datasets.

    Steps:
        1. Square padding
        2. Body/face cropping
        3. Normalization
        4. Caption generation

    Step 2 detection targets:
        - 'body_or_face'
        - 'face_only'

    Step 2 crop types:
        - 'square'
        - 'square_expand'
        - 'maxspace'
    """

    def __init__(
        self,
        step2_variant: str = "simple",
        step2_crop_type: str = "square",
        step2_expand_ratio: float = 1.4,
        step2_model_body: str = "yolov8n",
        step2_model_face: str = "dlib",
        step2_detection_target: str = "body_or_face",
        step3_size: int = 512,
        step4_mode: str = "concise",
        step4_model: str = "blip-base",
        step4_max_image_size: int = 1024,
        step4_skip_existing: bool = True,
        step4_replace_word: Optional[str] = None,
        step4_replace_token: Optional[str] = None,
        step4_replace_word_case_sensitive: bool = False,
    ):
        from src.logic import (
            step1_square_padding,
            step3_normalize,
            step4_create_captions,
        )

        if step2_detection_target not in {"body_or_face", "face_only"}:
            raise ValueError("step2_detection_target must be 'body_or_face' or 'face_only'")

        valid_crop_types = {"square", "square_expand", "maxspace"}
        if step2_crop_type not in valid_crop_types:
            raise ValueError(f"step2_crop_type must be one of {sorted(valid_crop_types)}")

        if step2_expand_ratio < 1.0:
            raise ValueError("step2_expand_ratio must be >= 1.0")

        step2_func, step2_kwargs = self._build_step2(
            step2_variant=step2_variant,
            step2_crop_type=step2_crop_type,
            step2_expand_ratio=step2_expand_ratio,
            step2_model_body=step2_model_body,
            step2_model_face=step2_model_face,
            step2_detection_target=step2_detection_target,
        )

        self.steps = [
            (
                1,
                "Square Padding",
                step1_square_padding.ImagePadder().pad_images_to_square,
                {},
            ),
            (
                2,
                "Body/Face Cropping",
                step2_func,
                step2_kwargs,
            ),
            (
                3,
                "Normalization",
                step3_normalize.ImageNormalizer(size=step3_size).process_images,
                {},
            ),
            (
                4,
                "Caption Generation",
                step4_create_captions.generate_captions,
                {
                    "mode": step4_mode,
                    "model_name": step4_model,
                    "max_image_size": step4_max_image_size,
                    "skip_existing": step4_skip_existing,
                    "replace_word": step4_replace_word,
                    "replace_token": step4_replace_token,
                    "replace_word_case_sensitive": step4_replace_word_case_sensitive,
                },
            ),
        ]

        self._valid_steps = {step_num for step_num, _, _, _ in self.steps}

    @staticmethod
    def _build_step2(
        step2_variant: str,
        step2_crop_type: str,
        step2_expand_ratio: float,
        step2_model_body: str,
        step2_model_face: str,
        step2_detection_target: str,
    ):
        if step2_variant == "simple":
            from src.logic import step2_identification_simple as step2_script

            cropper = step2_script.BodyFaceCropper(
                crop_type=step2_crop_type,
                detection_target=step2_detection_target,
                expand_ratio=step2_expand_ratio,
            )
            return cropper.process_images, {}

        if step2_variant == "yolo":
            from src.logic import step2_identification_yolo as step2_script

            cropper = step2_script.YoloFaceBodyCropper(
                model_body=step2_model_body,
                model_face=step2_model_face,
                detection_target=step2_detection_target,
                expand_ratio=step2_expand_ratio,
            )
            return cropper.process_images, {"crop_type": step2_crop_type}

        raise ValueError(f"Unknown step2_variant: {step2_variant}")

    def _normalize_steps_to_run(self, steps_to_run: Optional[Sequence[int]]) -> list[int]:
        if steps_to_run is None:
            return [step[0] for step in self.steps]

        normalized = list(dict.fromkeys(steps_to_run))  # preserve order, remove duplicates
        invalid = [step for step in normalized if step not in self._valid_steps]
        if invalid:
            raise ValueError(f"Invalid step numbers: {invalid}. Valid steps: {sorted(self._valid_steps)}")

        return normalized

    def run_streaming(
        self,
        input_path: str,
        output_path: str,
        steps_to_run: Optional[Sequence[int]] = None,
        callbacks: Optional[dict] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> None:
        """
        Process images one-by-one from input_path to output_path.
        Maintains O(1) RAM usage regardless of dataset size and streams progress.
        """
        def call_cb(name, *args, **kwargs):
            if callbacks and name in callbacks:
                try:
                    callbacks[name](*args, **kwargs)
                except Exception as ex:
                    print(f"Callback {name} error: {ex}")

        def is_cancelled():
            return should_stop is not None and should_stop()

        in_p = Path(input_path)
        out_p = Path(output_path)
        out_p.mkdir(parents=True, exist_ok=True)

        if not in_p.exists() or not in_p.is_dir():
            raise ValueError(f"Input path is not a valid folder: {in_p}")

        steps = self._normalize_steps_to_run(steps_to_run)
        image_steps = [s for s in steps if s in (1, 2, 3)]
        total_phases = (1 if image_steps else 0) + (1 if 4 in steps else 0)

        call_cb("on_status", "Starting data preparation (streaming)...")
        current_phase = 0

        try:
            if image_steps:
                current_phase += 1
                call_cb("on_status", "Processing images (streaming mode)...")
                call_cb("on_progress", current_phase - 1, total_phases, "Processing images...")

                image_files = [f for f in sorted(os.listdir(in_p)) if is_image_file(str(in_p / f))]
                if not image_files:
                    raise ValueError(f"No valid image files found in {in_p}")

                total_images = len(image_files)
                step_map = {step_num: (step_func, step_kwargs) for step_num, _, step_func, step_kwargs in self.steps}

                for idx, fname in enumerate(image_files, 1):
                    if is_cancelled():
                        call_cb("on_status", "Cancelled by user.")
                        return

                    call_cb("on_subprogress", idx, total_images, fname)
                    img_path = str(in_p / fname)
                    try:
                        with Image.open(img_path) as im:
                            im.load()
                            current_items = [(fname, im.copy())]
                    except Exception as e:
                        print(f"Skipping {fname}: {e}")
                        continue

                    for step_num in image_steps:
                        step_func, step_kwargs = step_map[step_num]
                        current_items = step_func(current_items, **step_kwargs) if step_kwargs else step_func(current_items)
                        if not current_items:
                            break

                    if current_items:
                        save_images_to_folder(current_items, str(out_p))
                        # Automatically preserve and migrate existing .txt captions to match the new image filenames
                        src_txt_path = in_p / f"{Path(fname).stem}.txt"
                        if src_txt_path.exists() and src_txt_path.is_file():
                            try:
                                caption_content = src_txt_path.read_text(encoding="utf-8")
                                for out_fname, _ in current_items:
                                    dst_txt_path = out_p / f"{Path(out_fname).stem}.txt"
                                    if not dst_txt_path.exists():
                                        dst_txt_path.write_text(caption_content, encoding="utf-8")
                            except Exception as ex:
                                print(f"Warning: could not migrate caption for {fname}: {ex}")

                call_cb("on_progress", current_phase, total_phases, "Finished image processing")

            if 4 in steps:
                if is_cancelled():
                    call_cb("on_status", "Cancelled by user.")
                    return

                current_phase += 1
                call_cb("on_status", "Generating captions...")
                call_cb("on_progress", current_phase - 1, total_phases, "Generating captions...")

                caption_target = out_p if image_steps else in_p
                step4_entry = next(s for s in self.steps if s[0] == 4)
                _, _, step_func, step_kwargs = step4_entry
                self._run_step4(
                    step_func=step_func,
                    output_path=caption_target,
                    step_kwargs=step_kwargs,
                    callbacks=callbacks,
                    should_stop=should_stop,
                )
                call_cb("on_progress", current_phase, total_phases, "Finished captions")

            call_cb("on_status", "Data preparation completed successfully!")
            call_cb("on_progress", total_phases, total_phases, "Completed")
            call_cb("on_complete")

        except Exception as e:
            call_cb("on_error", str(e))
            raise

    def run(
        self,
        input_path: str,
        output_path: str,
        steps_to_run: Optional[Sequence[int]] = None,
        callbacks: Optional[dict] = None,
        should_stop: Optional[Callable[[], bool]] = None,
        streaming: bool = True,
    ) -> None:
        """
        Run specified steps in order.

        Args:
            input_path: Path to input images folder.
            output_path: Path to save processed images.
            steps_to_run: List of step numbers to execute (e.g. [1, 2, 4]).
                          If None, runs all steps.
            callbacks: Dict with optional handlers: 'on_status', 'on_progress', 'on_subprogress', 'on_complete', 'on_error'
            should_stop: Callable returning True if cancellation was requested.
            streaming: If True (default), processes images sequentially with O(1) RAM usage.
        """
        if streaming:
            return self.run_streaming(
                input_path=input_path,
                output_path=output_path,
                steps_to_run=steps_to_run,
                callbacks=callbacks,
                should_stop=should_stop,
            )
        def call_cb(name, *args, **kwargs):
            if callbacks and name in callbacks:
                try:
                    callbacks[name](*args, **kwargs)
                except Exception as ex:
                    print(f"Callback {name} error: {ex}")

        def is_cancelled():
            return should_stop is not None and should_stop()

        input_path = Path(input_path)
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        if not input_path.exists() or not input_path.is_dir():
            raise ValueError(f"Input path is not a valid folder: {input_path}")

        steps_to_run = self._normalize_steps_to_run(steps_to_run)
        total_steps = len(steps_to_run)
        call_cb("on_status", "Starting data preparation...")
        call_cb("on_progress", 0, total_steps, "Initializing...")

        try:
            # Fast path: only captioning requested, no need to load images into memory.
            if steps_to_run == [4]:
                if is_cancelled():
                    call_cb("on_status", "Cancelled by user.")
                    return
                call_cb("on_status", "Executing Step 4: Caption Generation...")
                call_cb("on_progress", 0, 1, "Generating captions...")
                self._run_step4_on_folder(
                    input_path=input_path,
                    output_path=output_path,
                    callbacks=callbacks,
                    should_stop=should_stop,
                )
                if is_cancelled():
                    call_cb("on_status", "Cancelled by user.")
                    return
                call_cb("on_status", "Completed successfully!")
                call_cb("on_progress", 1, 1, "Completed")
                call_cb("on_complete")
                return

            # Load images only if at least one image-processing step is requested.
            needs_image_pipeline = any(step in {1, 2, 3} for step in steps_to_run)
            tmp_images = read_images_from_folder(folder=str(input_path)) if needs_image_pipeline else None

            current_step_idx = 0
            for step_num, step_name, step_func, step_kwargs in self.steps:
                if step_num not in steps_to_run:
                    continue

                if is_cancelled():
                    call_cb("on_status", "Cancelled by user.")
                    return

                current_step_idx += 1
                msg = f"Step {step_num}: {step_name}..."
                print(f"Executing {msg}")
                call_cb("on_status", f"Running {msg}")
                call_cb("on_progress", current_step_idx - 1, total_steps, msg)

                if step_num == 4:
                    # Ensure latest processed images are on disk before captioning.
                    if tmp_images is not None:
                        save_images_to_folder(tmp_images, str(output_path))
                    self._run_step4(
                        step_func=step_func,
                        output_path=output_path,
                        step_kwargs=step_kwargs,
                        callbacks=callbacks,
                        should_stop=should_stop,
                    )
                else:
                    if tmp_images is None:
                        raise RuntimeError(f"Step {step_num} requires images loaded in memory.")

                    tmp_images = step_func(tmp_images, **step_kwargs) if step_kwargs else step_func(tmp_images)

                if is_cancelled():
                    call_cb("on_status", "Cancelled by user.")
                    return

                call_cb("on_progress", current_step_idx, total_steps, f"Finished {step_name}")

            # Save final images if captioning was not run.
            if 4 not in steps_to_run and tmp_images is not None:
                save_images_to_folder(tmp_images, str(output_path))

            call_cb("on_status", "Data preparation completed successfully!")
            call_cb("on_progress", total_steps, total_steps, "All steps completed.")
            call_cb("on_complete")

        except Exception as e:
            call_cb("on_error", str(e))
            raise

    def _run_step4(
        self,
        step_func,
        output_path: Path,
        step_kwargs: dict,
        callbacks: Optional[dict] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> None:
        kwargs = dict(step_kwargs)
        if callbacks and "on_subprogress" in callbacks:
            kwargs["on_progress"] = callbacks["on_subprogress"]
        if should_stop:
            kwargs["should_stop"] = should_stop
        step_func(str(output_path), **kwargs)

    def _run_step4_on_folder(
        self,
        input_path: Path,
        output_path: Path,
        callbacks: Optional[dict] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> None:
        """
        Caption directly from a folder.

        If input_path != output_path, copy/save the images first through the existing utility layer.
        This keeps step4 working against the output dataset folder.
        """
        if input_path.resolve() != output_path.resolve():
            images = read_images_from_folder(folder=str(input_path))
            save_images_to_folder(images, str(output_path))

        step4_entry = next(step for step in self.steps if step[0] == 4)
        _, _, step_func, step_kwargs = step4_entry
        self._run_step4(
            step_func=step_func,
            output_path=output_path,
            step_kwargs=step_kwargs,
            callbacks=callbacks,
            should_stop=should_stop,
        )


    def run_range(self, input_path: str, output_path: str, start: int, end: int) -> None:
        """
        Run steps from start to end (inclusive).

        Args:
            input_path: Path to input images folder.
            output_path: Path to save processed images.
            start: First step number (inclusive).
            end: Last step number (inclusive).
        """
        if start > end:
            raise ValueError(f"start must be <= end, got start={start}, end={end}")

        self.run(
            input_path=input_path,
            output_path=output_path,
            steps_to_run=list(range(start, end + 1)),
        )


if __name__ == "__main__":
    pipeline = DataPreparationPipeline(
        step2_variant="yolo",                 # "simple" or "yolo"
        step2_crop_type="square",
        step2_model_body="yolov8n",
        step2_model_face="dlib",
        step2_detection_target="face_only",  # or "body_or_face"
        step3_size=512,
        step4_mode="concise",
        step4_model="blip-base",
        step4_max_image_size=1024,
        step4_skip_existing=True,
    )

    # Run all steps
    # pipeline.run(input_path="input_images", output_path="output_images")

    # Run specific steps
    # pipeline.run(input_path="input_images", output_path="output_images", steps_to_run=[1, 3])

    # Run only captioning
    # pipeline.run(input_path="input_images", output_path="output_images", steps_to_run=[4])

    # Run a range
    # pipeline.run_range(input_path="input_images", output_path="output_images", start=2, end=4)
