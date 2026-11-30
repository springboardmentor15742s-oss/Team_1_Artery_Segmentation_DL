"""
image_service.py — Image Preprocessing Service
================================================
This file implements the basic preprocessing pipeline for uploaded medical images.

What is preprocessing?
When a medical image is uploaded, it may have different sizes, brightness levels,
or formats. Preprocessing standardizes the image so that in future milestones,
the AI model always receives consistent input.

Our preprocessing pipeline (Milestone 1):
1. Validate: Check the file exists and can be read
2. Load: Open the image using Pillow
3. Convert: Ensure the image is in RGB format (3 color channels)
4. Normalize: Scale pixel values to 0–1 range (then back to 0–255 for saving)
5. Resize: Resize to 512×512 pixels (standard for medical image models)
6. Enhance contrast: Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
   - This makes blood vessels more visible in retinal images
7. Save: Save the processed image to a separate folder
8. Update: Update the case status in the database

IMPORTANT:
- We save processed images SEPARATELY from originals
- We use nearest-neighbor for masks (not applicable here, for future use)
- All steps are explained so you understand what is happening
"""

import os
import cv2
import numpy as np
from PIL import Image
from sqlalchemy.orm import Session

from app.models.db_models import ImagingCase


# Target size for all processed images
# 512x512 is standard for many medical image segmentation models
TARGET_SIZE = (512, 512)


def get_processed_dir(upload_dir: str) -> str:
    """Return the path to the folder where processed images are saved."""
    processed_dir = os.path.join(os.path.dirname(upload_dir), "processed")
    os.makedirs(processed_dir, exist_ok=True)
    return processed_dir


def preprocess_image(image_path: str, output_path: str) -> dict:
    """
    Full preprocessing pipeline for a single medical image.

    Steps:
    1. Load the image
    2. Convert to RGB
    3. Resize to 512×512
    4. Apply CLAHE (contrast enhancement — helps see vessels)
    5. Normalize pixel values to 0–255
    6. Save the processed image

    Args:
        image_path: Path to the original uploaded image
        output_path: Path where the processed image will be saved

    Returns:
        A dictionary with info about the preprocessing result
    """
    result = {
        "success": False,
        "original_path": image_path,
        "output_path": output_path,
        "original_size": None,
        "processed_size": TARGET_SIZE,
        "steps_applied": [],
        "error": None
    }

    try:
        # ── Step 1: Load the image ──────────────────────────────────────────
        # We use Pillow first to handle .tif, .gif, and other special formats
        pil_image = Image.open(image_path)
        result["original_size"] = pil_image.size  # (width, height)
        result["steps_applied"].append("load")

        # ── Step 2: Convert to RGB ──────────────────────────────────────────
        # Some images are RGBA (with transparency) or grayscale (L mode).
        # We need RGB (3 channels: Red, Green, Blue) for consistency.
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")
        result["steps_applied"].append("convert_to_rgb")

        # Convert PIL image to NumPy array for OpenCV processing
        # OpenCV uses BGR order, Pillow uses RGB — so we convert
        image_np = np.array(pil_image)          # RGB numpy array
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)  # to BGR for OpenCV

        # ── Step 3: Resize to 512×512 ───────────────────────────────────────
        # INTER_AREA is best for shrinking images (avoids aliasing/pixelation)
        image_resized = cv2.resize(image_bgr, TARGET_SIZE, interpolation=cv2.INTER_AREA)
        result["steps_applied"].append(f"resize_to_{TARGET_SIZE[0]}x{TARGET_SIZE[1]}")

        # ── Step 4: CLAHE Contrast Enhancement ──────────────────────────────
        # CLAHE = Contrast Limited Adaptive Histogram Equalization
        # This is particularly useful for retinal images where blood vessels
        # can be hard to see. It enhances local contrast without oversaturating.
        #
        # We apply CLAHE to each color channel separately on the LAB color space:
        # LAB splits image into: L (lightness), A (green-red), B (blue-yellow)
        # We only enhance L (lightness) to avoid changing colors unnaturally.
        image_lab = cv2.cvtColor(image_resized, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(image_lab)

        # Create CLAHE: clipLimit=2.0 limits over-amplification, tileGridSize=(8,8)
        # divides image into 8x8 tiles for local contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_channel)

        # Merge channels back and convert to BGR
        image_lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
        image_enhanced = cv2.cvtColor(image_lab_enhanced, cv2.COLOR_LAB2BGR)
        result["steps_applied"].append("clahe_contrast_enhancement")

        # ── Step 5: Normalize pixel values ──────────────────────────────────
        # Pixel values range from 0 to 255 in a normal image.
        # We normalize to 0.0–1.0 range (float), then scale back to 0–255 (uint8).
        # This ensures all images have the same intensity scale.
        image_normalized = image_enhanced.astype(np.float32) / 255.0
        image_final = (image_normalized * 255).astype(np.uint8)
        result["steps_applied"].append("normalize_intensity")

        # ── Step 6: Save the processed image ────────────────────────────────
        # Save as PNG for lossless quality (even if original was TIFF or JPEG)
        cv2.imwrite(output_path, image_final)
        result["steps_applied"].append("save")
        result["success"] = True

    except Exception as e:
        result["error"] = str(e)
        result["success"] = False

    return result


def run_basic_preprocessing(case_id: int, image_path: str, db: Session) -> None:
    """
    Run the preprocessing pipeline for an uploaded case image
    and update the case status in the database.

    Called automatically after a successful image upload.

    Args:
        case_id: The database ID of the imaging case
        image_path: Path to the uploaded original image
        db: Database session
    """
    # Update status to "preprocessing" so the frontend can show progress
    case = db.query(ImagingCase).filter(ImagingCase.id == case_id).first()
    if not case:
        return

    case.status = "preprocessing"
    db.commit()

    # Determine where to save the processed image
    upload_dir = os.path.dirname(image_path)
    processed_dir = get_processed_dir(upload_dir)
    original_basename = os.path.basename(image_path)
    processed_filename = f"processed_{original_basename.rsplit('.', 1)[0]}.png"
    output_path = os.path.join(processed_dir, processed_filename)

    # Run the preprocessing pipeline
    result = preprocess_image(image_path, output_path)

    # Update case status based on result
    if result["success"]:
        case.status = "ready"
        print(f"[INFO] Preprocessing complete for case {case_id}: {result['steps_applied']}")
    else:
        case.status = "failed"
        print(f"[ERROR] Preprocessing failed for case {case_id}: {result['error']}")

    db.commit()
