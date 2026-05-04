try:
    import os

    try:
        import pytesseract
        PYTESSERACT_AVAILABLE = True
    except Exception:
        pytesseract = None
        PYTESSERACT_AVAILABLE = False
    PYTESSERACT_AVAILABLE = True
except Exception:
    pytesseract = None
    PYTESSERACT_AVAILABLE = False

import cv2
from PIL import Image
import numpy as np

# Windows tesseract path (adjust if Tesseract is installed elsewhere)
if PYTESSERACT_AVAILABLE:
    # Allow overriding tesseract binary path via environment variable for portability
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd:
        try:
            pytesseract.pytesseract.tesseract_cmd = env_cmd
        except Exception:
            pass
    else:
        # Default Windows install location (explicitly set since you installed Tesseract)
        default_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        try:
            pytesseract.pytesseract.tesseract_cmd = default_path
        except Exception:
            pass




def _preprocess_variants(image_path):
    """
    Returns a list of processed images (as numpy arrays) for OCR.
    Each variant uses a different preprocessing pipeline.
    """
    img = cv2.imread(image_path)
    if img is None:
        return []

    variants = []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    # Upscale if small
    if min(height, width) < 1000:
        gray = cv2.resize(gray, (width * 2, height * 2), interpolation=cv2.INTER_CUBIC)

    # Denoise
    denoised = cv2.fastNlMeansDenoising(gray, None, 30, 7, 21)

    # Variant 1: Adaptive threshold
    try:
        adap = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        adap = cv2.morphologyEx(adap, cv2.MORPH_OPEN, kernel)
        variants.append(adap)
    except Exception:
        pass

    # Variant 2: Otsu threshold
    try:
        _, otsu = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append(otsu)
    except Exception:
        pass

    # Variant 3: Just denoised grayscale
    variants.append(denoised)

    # Variant 4: Original grayscale
    variants.append(gray)

    return variants



def extract_text(image_path):
    """
    Extract as much text as possible from an image using multiple preprocessing variants and Tesseract.
    Returns a dictionary: {"text_detected": <str>}.
    """
    if not PYTESSERACT_AVAILABLE or pytesseract is None:
        return {"text_detected": ""}

    try:
        variants = _preprocess_variants(image_path)
        results = set()
        custom_config = '--psm 6'
        for variant in variants:
            try:
                pil_image = Image.fromarray(variant)
                text = pytesseract.image_to_string(pil_image, config=custom_config)
                if text:
                    # Split into lines, strip, and add non-empty lines
                    for line in text.splitlines():
                        line = line.strip()
                        if line:
                            results.add(line)
            except Exception:
                continue
        # Also try the original image as a fallback
        try:
            text_orig = pytesseract.image_to_string(Image.open(image_path), config=custom_config)
            for line in text_orig.splitlines():
                line = line.strip()
                if line:
                    results.add(line)
        except Exception:
            pass
        # Join all unique lines in reading order
        text_detected = '\n'.join(sorted(results, key=lambda x: text_orig.find(x) if x in text_orig else 9999))
        return {"text_detected": text_detected}
    except Exception:
        return {"text_detected": ""}
