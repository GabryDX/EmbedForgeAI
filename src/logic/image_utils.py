import os
from typing import List, Tuple
from PIL import Image

def is_image_file(file_path: str) -> bool:
    """
    Check if a file is a valid image (by extension and format verification).
    """
    # Fast pre-check by extension
    if not any(file_path.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif', '.webp']):
        return False
    
    # Strong verification by attempting to open
    try:
        with Image.open(file_path) as img:
            return True
    except Exception:
        return False

def read_images_from_folder(folder: str) -> List[Tuple[str, Image.Image]]:
    """
    Load all supported images from a folder.
    Returns: List of (filename, PIL.Image) tuples.
    """
    images = []
    for fname in os.listdir(folder):
        path = os.path.join(folder, fname)
        if is_image_file(path):
            try:
                img = Image.open(path)
                images.append((fname, img))
            except Exception as e:
                print(f"Skipping {fname}: {e}")
    return images

def save_images_to_folder(images: List[Tuple[str, Image.Image]], out_folder: str) -> None:
    """
    Save images to a folder.
    Args:
        images: List of (filename, PIL.Image) tuples.
        out_folder: Output directory path.
    """
    os.makedirs(out_folder, exist_ok=True)
    for fname, img in images:
        out_path = os.path.join(out_folder, fname)
        try:
            img.save(out_path)
            print(f"Saved: {out_path}")
        except Exception as e:
            print(f"Failed to save {out_path}: {e}")

def square_crop(img: Image.Image, x: int, y: int, w: int, h: int) -> Image.Image:
    """
    Crop a square region centered on the bounding box (x, y, w, h).
    The square size is the max of w, h, clipped to image boundaries.
    Args:
        img: Input image.
        x, y, w, h: Bounding box coordinates and size.
    Returns:
        Cropped square image.
    """
    size = max(w, h)
    cx, cy = x + w // 2, y + h // 2
    left = max(cx - size // 2, 0)
    top = max(cy - size // 2, 0)
    right = min(left + size, img.width)
    bottom = min(top + size, img.height)
    return img.crop((left, top, right, bottom))

def square_crop_expand(img: Image.Image, x: int, y: int, w: int, h: int, expand_ratio: float = 1.4) -> Image.Image:
    """
    Crop a moderately expanded square region centered on the bounding box (x, y, w, h).

    This is an intermediate crop between square_crop() and square_crop_max_space():
    - larger than the tight square crop
    - smaller than the maximum available centered square

    Args:
        img: Input image.
        x, y, w, h: Bounding box coordinates and size.
        expand_ratio: Multiplier applied to the base square size.

    Returns:
        Cropped square image.
    """
    base_size = max(w, h)
    cx, cy = x + w // 2, y + h // 2

    target_size = int(base_size * expand_ratio)

    max_half_size = min(cx, img.width - cx, cy, img.height - cy)
    max_size = int(max_half_size * 2)

    size = min(target_size, max_size)

    left = int(cx - size // 2)
    top = int(cy - size // 2)
    right = left + size
    bottom = top + size

    return img.crop((left, top, right, bottom))

def square_crop_max_space(img: Image.Image, x: int, y: int, w: int, h: int) -> Image.Image:
    """
    Crop the largest square centered on the bounding box (x, y, w, h) that fits in the image.
    Args:
        img: Input image.
        x, y, w, h: Bounding box coordinates and size.
    Returns:
        Cropped square image (maximizes available space).
    """
    cx = x + w // 2
    cy = y + h // 2
    left_space = cx
    right_space = img.width - cx
    top_space = cy
    bottom_space = img.height - cy
    half_size = min(left_space, right_space, top_space, bottom_space)
    left = int(cx - half_size)
    top = int(cy - half_size)
    right = int(cx + half_size)
    bottom = int(cy + half_size)
    return img.crop((left, top, right, bottom))
