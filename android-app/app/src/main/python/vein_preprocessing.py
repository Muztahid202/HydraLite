"""
Vein Image Preprocessing Module for Android (via Chaquopy)

Frame sharpness helpers and vein mask generation (Approach 3 / Stage 7 pipeline):
- Stages 0-6: CLAHE -> Gaussian -> adaptive threshold -> morphology (KT pipeline)
- Stage 7: connected-component dot-noise removal (dorsal/wrist-specific thresholds)

YOLO ROI inference is handled in Kotlin. This module handles mask generation only.
"""

import cv2
import numpy as np
from skimage.measure import label, regionprops

# ── Per-modality KT pipeline config (from vein-mask-generation-approach3 notebook) ──
DORSAL_CFG = {
    "clahe_clip": 3.0,
    "clahe_tile": (8, 8),
    "smooth_k": 11,
    "block_size": 51,
    "C_offset": 4,
}

WRIST_CFG = {
    "clahe_clip": 3.0,
    "clahe_tile": (8, 8),
    "smooth_k": 11,
    "block_size": 51,
    "C_offset": 2,
}

# Tuned Stage-7 dot-noise thresholds (FINAL_THRESHOLDS from notebook Cell 12)
FINAL_THRESHOLDS = {
    "dorsal": {"min_area": 50, "min_eccentricity": 0.70},
    "wrist": {"min_area": 30, "min_eccentricity": 0.75},
}


def get_cfg(view_type: str) -> dict:
    return DORSAL_CFG if "dorsal" in view_type.lower() else WRIST_CFG


def get_modality_group(view_type: str) -> str:
    return "dorsal" if "dorsal" in view_type.lower() else "wrist"


def get_padded_crop_dims(width, height, x1, y1, x2, y2):
    """Return (crop_width, crop_height) matching load_gray_crop padding logic."""
    px = max(int((x2 - x1) * 0.05), 4)
    py = max(int((y2 - y1) * 0.05), 4)
    crop_w = min(width, x2 + px) - max(0, x1 - px)
    crop_h = min(height, y2 + py) - max(0, y1 - py)
    if crop_w >= 20 and crop_h >= 20:
        return crop_w, crop_h
    return width, height


def load_gray_crop_from_bytes(image_bytes, width, height, x1, y1, x2, y2):
    """Load ROI image, convert to grayscale, crop to bounding box with 5% padding."""
    image = np.frombuffer(image_bytes, dtype=np.uint8).reshape((height, width, 4))
    gray = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
    h, w = gray.shape
    px = max(int((x2 - x1) * 0.05), 4)
    py = max(int((y2 - y1) * 0.05), 4)
    crop = gray[
        max(0, y1 - py) : min(h, y2 + py),
        max(0, x1 - px) : min(w, x2 + px),
    ]
    if crop.shape[0] >= 20 and crop.shape[1] >= 20:
        return crop
    return gray


def run_kt_pipeline(gray, cfg):
    """
    Stages 0-6 KT morphology pipeline.
    Returns (stages[0..6], hand_mask).
    """
    clahe = cv2.createCLAHE(clipLimit=cfg["clahe_clip"], tileGridSize=cfg["clahe_tile"])
    morph_k = np.ones((5, 5), np.uint8)
    gk = cfg["smooth_k"]
    bs = cfg["block_size"]
    bs = bs if bs % 2 == 1 else bs + 1
    c_offset = cfg["C_offset"]

    s0 = gray.copy()
    s1 = clahe.apply(s0)
    s2 = cv2.GaussianBlur(s1, (gk, gk), sigmaX=0)

    _, hm = cv2.threshold(s0, 10, 255, cv2.THRESH_BINARY)
    hm = hm.astype(np.uint8)

    s3 = cv2.adaptiveThreshold(
        s2,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=bs,
        C=c_offset,
    )
    s3 = cv2.bitwise_and(s3, s3, mask=hm)

    s4 = cv2.erode(s3, morph_k, iterations=1)
    s5 = cv2.dilate(s4, morph_k, iterations=1)
    s6 = cv2.morphologyEx(s5, cv2.MORPH_OPEN, morph_k, iterations=1)
    s6 = cv2.bitwise_and(s6, s6, mask=hm)

    return [s0, s1, s2, s3, s4, s5, s6], hm


def remove_dot_noise(mask, min_area=50, min_eccentricity=0.75, connectivity=2):
    """
    Stage 7 — dot-noise removal (matches vein-mask-generation-approach3 notebook).

    skimage connectivity=2 is 8-connected (same as OpenCV connectivity=8).
    """
    binary = (mask > 0).astype(np.uint8)
    labeled = label(binary, connectivity=connectivity)
    out = np.zeros_like(binary)

    for region in regionprops(labeled):
        area = region.area
        ecc = region.eccentricity

        if area >= min_area * 4:
            out[labeled == region.label] = 1
            continue

        if area >= min_area and ecc >= min_eccentricity:
            out[labeled == region.label] = 1

    return (out * 255).astype(np.uint8)


def run_full_pipeline(gray, cfg, min_area, min_eccentricity):
    """Run stages 0-6 then Stage 7 dot-noise removal. Returns (stages incl. s7, hand_mask)."""
    stages, hm = run_kt_pipeline(gray, cfg)
    s7 = remove_dot_noise(
        stages[6],
        min_area=min_area,
        min_eccentricity=min_eccentricity,
    )
    s7 = cv2.bitwise_and(s7, s7, mask=hm)
    stages.append(s7)
    return stages, hm


def compute_sharpness_fft(image_bytes, width, height, radius=30):
    """
    Computes sharpness using High Frequency Magnitude via FFT.
    
    Args:
        image_bytes: Grayscale image as byte array from Android
        width: Image width
        height: Image height
        radius: Radius for high-pass filter (default: 30)
    
    Returns:
        Sharpness value as float
    """
    # Convert bytes to numpy array
    img_array = np.frombuffer(image_bytes, dtype=np.uint8).reshape((height, width))
    
    rows, cols = img_array.shape
    crow, ccol = rows // 2, cols // 2

    # Compute FFT
    f = np.fft.fft2(img_array)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = np.abs(fshift)

    # Create a mask to block low frequencies (center)
    mask = np.ones((rows, cols), np.uint8)
    y, x = np.ogrid[:rows, :cols]
    # Create circular mask for the center
    mask_area = (x - ccol)**2 + (y - crow)**2 <= radius**2
    mask[mask_area] = 0

    # Extract high frequencies
    high_freq_magnitude = magnitude_spectrum * mask

    # Sum of high frequency magnitude represents sharpness
    return float(np.sum(high_freq_magnitude))


def apply_clahe(image_bytes, width, height):
    """
    Apply CLAHE to a grayscale image.
    
    Args:
        image_bytes: Grayscale image as byte array
        width: Image width
        height: Image height
    
    Returns:
        CLAHE-enhanced image as bytes
    """
    # Convert bytes to numpy array
    image = np.frombuffer(image_bytes, dtype=np.uint8).reshape((height, width))
    
    # Apply CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_result = clahe.apply(image)
    
    return clahe_result.tobytes()


def apply_gaussian_filter(image_bytes, width, height, kernel_size=11):
    """
    Apply Gaussian filter to an image.
    
    Args:
        image_bytes: Grayscale image as byte array
        width: Image width
        height: Image height
        kernel_size: Gaussian kernel size (default: 11)
    
    Returns:
        Filtered image as bytes
    """
    # Convert bytes to numpy array
    image = np.frombuffer(image_bytes, dtype=np.uint8).reshape((height, width))
    
    # Apply Gaussian filter
    gaussian_result = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    
    return gaussian_result.tobytes()


def preprocess_roi_image(image_bytes, width, height, x1, y1, x2, y2, view_type="dorsal"):
    """
    Full vein mask generation pipeline (Approach 3 / Stage 7).

    1. Grayscale crop with 5% bbox padding
    2. KT pipeline (CLAHE -> Gaussian -> adaptive threshold -> morphology)
    3. Dot-noise removal with dorsal/wrist-specific thresholds

    Args:
        image_bytes: Color image as byte array (RGBA format from Android)
        width, height: Full ROI image dimensions
        x1, y1, x2, y2: Bounding box coordinates on the full ROI image
        view_type: "dorsal" or "wrist" — selects config and Stage-7 thresholds

    Returns:
        Stage-7 binary vein mask as bytes (grayscale uint8, 0 or 255)
    """
    if not image_bytes or len(image_bytes) == 0:
        raise ValueError("Empty image bytes provided")
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid dimensions: {width}x{height}")
    if x1 >= x2 or y1 >= y2:
        raise ValueError(f"Invalid bounding box: ({x1},{y1}) to ({x2},{y2})")

    gray = load_gray_crop_from_bytes(image_bytes, width, height, x1, y1, x2, y2)
    cfg = get_cfg(view_type)
    group = get_modality_group(view_type)
    thresholds = FINAL_THRESHOLDS[group]

    stages, hm = run_full_pipeline(
        gray,
        cfg,
        thresholds["min_area"],
        thresholds["min_eccentricity"],
    )
    s7 = stages[7]
    s7 = cv2.bitwise_and(s7, s7, mask=hm)

    return {
        "width": int(s7.shape[1]),
        "height": int(s7.shape[0]),
        "data": s7.tobytes(),
    }


def estimate_roi_area_fast(image_bytes, width, height):
    """
    Fast ROI area estimation using simple bounding box detection.
    Used for frame selection, not final ROI extraction.
    
    Args:
        image_bytes: Color image as byte array (RGBA format)
        width: Image width
        height: Image height
    
    Returns:
        Estimated ROI area in pixels
    """
    # Convert bytes to numpy array (RGBA format)
    image = np.frombuffer(image_bytes, dtype=np.uint8).reshape((height, width, 4))
    
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
    
    # Simple thresholding to find hand region (non-black areas)
    _, binary = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
    
    # Count non-zero pixels as ROI area
    area = cv2.countNonZero(binary)
    
    return int(area)


def decode_yolo_mask(proto_data, mask_coeffs, proto_height, proto_width, 
                     target_height, target_width, threshold=0.5):
    """
    Decode YOLO segmentation mask from prototypes and coefficients.
    
    This is a helper function for ROI extraction. The actual YOLO inference
    is done in Kotlin, but the mask decoding can be done in Python for consistency.
    
    Args:
        proto_data: Flattened prototype data (160*160*32 elements)
        mask_coeffs: Mask coefficients (32 elements) from best detection
        proto_height: Prototype height (160)
        proto_width: Prototype width (160)
        target_height: Target image height
        target_width: Target image width
        threshold: Mask threshold (default: 0.5)
    
    Returns:
        Binary mask as bytes (target_height x target_width)
    """
    # Convert Java ArrayList to Python list using Java size() method
    proto_size = proto_data.size()
    proto_list = [proto_data.get(i) for i in range(proto_size)]
    
    coeff_size = mask_coeffs.size()
    coeff_list = [mask_coeffs.get(i) for i in range(coeff_size)]
    
    # Reshape proto data to (25600, 32)
    proto_flat = np.array(proto_list, dtype=np.float32).reshape(-1, 32)
    
    # Convert mask coeffs to numpy array
    coeff = np.array(coeff_list, dtype=np.float32)
    
    # Decode mask: proto_flat @ coeff
    mask_pred = proto_flat @ coeff
    mask_pred = mask_pred.reshape(proto_height, proto_width)
    
    # Apply sigmoid
    mask_pred = 1 / (1 + np.exp(-mask_pred))
    
    # Resize mask to target size with LINEAR interpolation
    mask_resized = cv2.resize(mask_pred, (target_width, target_height), 
                             interpolation=cv2.INTER_LINEAR)
    
    # Threshold to create binary mask
    mask_binary = (mask_resized > threshold).astype(np.uint8) * 255
    
    return mask_binary.tobytes()


def create_masked_roi(image_bytes, mask_bytes, bbox_coords, width, height):
    """
    Create a masked ROI image with the hand visible only within the bounding box.
    Rest of the image is black.
    
    Args:
        image_bytes: Original color image as byte array (RGBA format)
        mask_bytes: Binary mask as byte array (grayscale)
        bbox_coords: [x1, y1, x2, y2] bounding box coordinates
        width: Image width
        height: Image height
    
    Returns:
        Masked ROI image as bytes (RGBA format)
    """
    # Convert bytes to numpy arrays
    if not image_bytes or len(image_bytes) == 0:
        raise ValueError("Empty image bytes provided")
    if not mask_bytes or len(mask_bytes) == 0:
        raise ValueError("Empty mask bytes provided")
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid dimensions: {width}x{height}")
    
    image = np.frombuffer(image_bytes, dtype=np.uint8).reshape((height, width, 4))
    mask = np.frombuffer(mask_bytes, dtype=np.uint8).reshape((height, width))
    
     # ✅ FIX: Java ArrayList access
    x1 = bbox_coords.get(0)
    y1 = bbox_coords.get(1)
    x2 = bbox_coords.get(2)
    y2 = bbox_coords.get(3)
    
    # Validate bounding box
    if x1 >= x2 or y1 >= y2:
        raise ValueError(f"Invalid bounding box: ({x1},{y1}) to ({x2},{y2})")
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
        raise ValueError(f"Bounding box out of bounds: ({x1},{y1}) to ({x2},{y2}) for image {width}x{height}")
    
    # Create a black canvas with same dimensions as original image
    masked_full_image = np.zeros_like(image)
    
    # Crop the region within bounding box from both image and mask
    cropped_img = image[y1:y2, x1:x2]
    cropped_mask = mask[y1:y2, x1:x2]
    
    # Validate cropped regions are not empty
    if cropped_img.size == 0:
        raise ValueError(f"Cropped image is empty with bbox ({x1},{y1}) to ({x2},{y2})")
    if cropped_mask.size == 0:
        raise ValueError(f"Cropped mask is empty with bbox ({x1},{y1}) to ({x2},{y2})")
    
    # Convert image to BGR for OpenCV operations
    cropped_img_bgr = cv2.cvtColor(cropped_img, cv2.COLOR_RGBA2BGR)
    
    # Apply mask to cropped region
    masked_roi = cv2.bitwise_and(cropped_img_bgr, cropped_img_bgr, mask=cropped_mask)
    
    # Convert back to RGBA
    masked_roi_rgba = cv2.cvtColor(masked_roi, cv2.COLOR_BGR2RGBA)
    
    # Place the masked ROI back onto the black canvas at the same position
    masked_full_image[y1:y2, x1:x2] = masked_roi_rgba
    
    return masked_full_image.tobytes()


# Utility functions for image format conversion

def rgba_to_gray(image_bytes, width, height):
    """Convert RGBA image to grayscale."""
    image = np.frombuffer(image_bytes, dtype=np.uint8).reshape((height, width, 4))
    gray = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
    return gray.tobytes()


def bgr_to_rgb(image_bytes, width, height):
    """Convert BGR image to RGB."""
    image = np.frombuffer(image_bytes, dtype=np.uint8).reshape((height, width, 3))
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return rgb.tobytes()


def get_cropped_dimensions(x1, y1, x2, y2):
    """
    Get dimensions of cropped region.
    
    Returns:
        (width, height) tuple
    """
    return (x2 - x1, y2 - y1)
