import os
from typing import List, Tuple
from PIL import Image

MAX_IMAGE_DIMENSION = 16384  # Reasonable upper bound per side to prevent decompression bombs

def is_image_file(file_path: str, max_dimension: int = MAX_IMAGE_DIMENSION) -> bool:
    """
    Check if a file is a valid image (by extension, format verification, and dimension sanity check).
    """
    # Fast pre-check by extension
    if not any(file_path.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif', '.webp']):
        return False

    # Strong verification by attempting to open and verify dimensions
    try:
        with Image.open(file_path) as img:
            img.verify()
            w, h = img.size
            if w <= 0 or h <= 0 or w > max_dimension or h > max_dimension:
                return False
            return True
    except Exception:
        return False

def read_images_from_folder(folder: str) -> List[Tuple[str, Image.Image]]:
    """
    Load all supported images from a folder in deterministic sorted order.
    Returns: List of (filename, PIL.Image) tuples with closed file descriptors.
    """
    images = []
    if not os.path.isdir(folder):
        return images

    for fname in sorted(os.listdir(folder)):
        path = os.path.join(folder, fname)
        if is_image_file(path):
            try:
                with Image.open(path) as img:
                    img.load()
                    images.append((fname, img.copy()))
            except Exception as e:
                print(f"Skipping {fname}: {e}")
    return images

def save_images_to_folder(images: List[Tuple[str, Image.Image]], out_folder: str) -> None:
    """
    Save images to a folder, guarding against path traversal in filenames.
    Args:
        images: List of (filename, PIL.Image) tuples.
        out_folder: Output directory path.
    """
    os.makedirs(out_folder, exist_ok=True)
    for fname, img in images:
        safe_fname = os.path.basename(fname)
        out_path = os.path.join(out_folder, safe_fname)
        try:
            img.save(out_path)
            print(f"Saved: {out_path}")
        except Exception as e:
            print(f"Failed to save {out_path}: {e}")

def square_crop(img: Image.Image, x: int, y: int, w: int, h: int) -> Image.Image:
    """
    Crop a square region centered on the bounding box (x, y, w, h).
    The square size is max(w, h), bounded by image dimensions, and shifted
    to stay within image boundaries without truncating into a non-square rectangle.
    Args:
        img: Input image.
        x, y, w, h: Bounding box coordinates and size.
    Returns:
        Cropped square image.
    """
    base_dim = max(w, h)
    if base_dim <= 0:
        base_dim = min(img.width, img.height)
    size = min(base_dim, img.width, img.height)
    cx, cy = x + w // 2, y + h // 2
    left = cx - size // 2
    top = cy - size // 2
    if left < 0:
        left = 0
    elif left + size > img.width:
        left = img.width - size
    if top < 0:
        top = 0
    elif top + size > img.height:
        top = img.height - size
    return img.crop((left, top, left + size, top + size))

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
    if base_size <= 0:
        base_size = min(img.width, img.height)
    target_size = int(base_size * expand_ratio)
    size = min(target_size, img.width, img.height)
    cx, cy = x + w // 2, y + h // 2
    left = cx - size // 2
    top = cy - size // 2
    if left < 0:
        left = 0
    elif left + size > img.width:
        left = img.width - size
    if top < 0:
        top = 0
    elif top + size > img.height:
        top = img.height - size
    return img.crop((left, top, left + size, top + size))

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


def inspect_dataset_folder(folder_path: str) -> dict:
    """
    Quickly scan a directory and collect dataset diagnostics:
    count, format breakdown, resolution range, corrupt file count.
    Reads image headers without decoding the full bitmap.
    """
    stats = {
        "exists": False,
        "is_dir": False,
        "total_files": 0,
        "image_count": 0,
        "non_image_count": 0,
        "corrupt_count": 0,
        "formats": {},
        "min_res": None,
        "max_res": None,
        "images": [],
    }
    if not folder_path or not os.path.exists(folder_path):
        return stats

    stats["exists"] = True
    if not os.path.isdir(folder_path):
        return stats
    stats["is_dir"] = True

    try:
        entries = sorted(os.listdir(folder_path))
    except Exception:
        return stats

    stats["total_files"] = len(entries)
    supported_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif", ".webp"}

    for name in entries:
        full_p = os.path.join(folder_path, name)
        if not os.path.isfile(full_p):
            continue
        ext = os.path.splitext(name)[1].lower()
        if ext not in supported_exts:
            stats["non_image_count"] += 1
            continue

        try:
            with Image.open(full_p) as img:
                w, h = img.size
                fmt = img.format or ext.lstrip(".").upper()
                stats["image_count"] += 1
                stats["images"].append(name)
                stats["formats"][fmt] = stats["formats"].get(fmt, 0) + 1
                if stats["min_res"] is None or (w * h < stats["min_res"][0] * stats["min_res"][1]):
                    stats["min_res"] = (w, h)
                if stats["max_res"] is None or (w * h > stats["max_res"][0] * stats["max_res"][1]):
                    stats["max_res"] = (w, h)
        except Exception:
            stats["corrupt_count"] += 1

    return stats


def inspect_training_dataset_folder(folder_path: str) -> dict:
    """
    Scan a training directory and check image-caption pair alignment (.txt alongside image).
    """
    stats = inspect_dataset_folder(folder_path)
    stats["captioned_count"] = 0
    stats["missing_caption_count"] = 0
    stats["missing_caption_files"] = []
    stats["empty_caption_count"] = 0

    if not stats["exists"] or not stats["is_dir"] or stats["image_count"] == 0:
        return stats

    for img_name in stats["images"]:
        stem = os.path.splitext(img_name)[0]
        txt_path = os.path.join(folder_path, f"{stem}.txt")
        if os.path.isfile(txt_path):
            try:
                with open(txt_path, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                if content:
                    stats["captioned_count"] += 1
                else:
                    stats["empty_caption_count"] += 1
            except Exception:
                stats["missing_caption_count"] += 1
                stats["missing_caption_files"].append(img_name)
        else:
            stats["missing_caption_count"] += 1
            stats["missing_caption_files"].append(img_name)

    return stats

