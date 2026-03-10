"""
Image Analysis Module
OCR text extraction from internship poster images using Tesseract
"""

import os
import re
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def check_tesseract():
    """Check if pytesseract + Tesseract is available."""
    try:
        import pytesseract
        # Try common Windows installation paths
        tesseract_paths = [
            r'C:\Program Files\Tesseract-OCR\tesseract.exe',
            r'C:\Program Files (x86)\Tesseract-OCR\tesseract.exe',
        ]
        for path in tesseract_paths:
            if os.path.exists(path):
                pytesseract.pytesseract.tesseract_cmd = path
                break
        pytesseract.get_tesseract_version()
        return True, pytesseract
    except Exception as e:
        return False, None

def analyze_image(file_path):
    """
    Extract text from an image using OCR, then assess image quality.
    Returns extracted text + image metadata.
    """
    result = {
        "extracted_text": "",
        "ocr_available": False,
        "image_info": {},
        "image_quality": {},
        "ocr_error": None
    }

    # Image quality checks (always available)
    try:
        img = Image.open(file_path)
        width, height = img.size
        mode = img.mode
        file_size = os.path.getsize(file_path)

        result["image_info"] = {
            "width": width,
            "height": height,
            "mode": mode,
            "format": img.format or "Unknown",
            "file_size_kb": round(file_size / 1024, 1)
        }

        # Quality assessment
        quality_issues = []
        quality_score = 100

        if width < 400 or height < 400:
            quality_issues.append("Very low resolution (possible rushed/fake design)")
            quality_score -= 20

        if file_size < 50 * 1024:
            quality_issues.append("Very small file size (may indicate poor quality poster)")
            quality_score -= 10

        aspect = width / max(height, 1)
        if aspect < 0.3 or aspect > 3.5:
            quality_issues.append("Unusual aspect ratio (not standard poster format)")
            quality_score -= 10

        result["image_quality"] = {
            "score": max(0, quality_score),
            "issues": quality_issues
        }

    except Exception as e:
        result["image_quality"] = {"score": 50, "issues": [f"Could not assess image: {str(e)}"]}

    # OCR
    ocr_available, pytesseract = check_tesseract()

    if ocr_available:
        try:
            img = Image.open(file_path)
            # Upscale small images for better OCR
            if img.width < 800:
                scale = 800 / img.width
                img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)

            if img.mode != 'RGB':
                img = img.convert('RGB')

            text = pytesseract.image_to_string(img, lang='eng', config='--psm 3')
            text = text.strip()

            result["extracted_text"] = text
            result["ocr_available"] = True

        except Exception as e:
            result["ocr_error"] = str(e)
            result["ocr_available"] = False
    else:
        result["ocr_error"] = (
            "Tesseract OCR is not installed. To enable image analysis:\n"
            "1. Download Tesseract from: https://github.com/UB-Mannheim/tesseract/wiki\n"
            "2. Install it (default path: C:\\Program Files\\Tesseract-OCR\\)\n"
            "3. Restart the backend server."
        )

    return result
