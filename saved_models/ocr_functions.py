import cv2
import pytesseract
import re

def extract_text_from_image(image_path):

    # 1. Load Image
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Image not found. Check the image path.")

    # 2. Grayscale Conversion
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 3. Upscale Small Text
    gray = cv2.resize(gray, None, fx=2, fy=2,
                      interpolation=cv2.INTER_CUBIC)

    # 4. Denoising
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 5. Otsu Thresholding
    _, binary = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # 6. Text Extraction
    text = pytesseract.image_to_string(
        binary, lang="eng", config="--psm 6"
    )

    # 7. Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # 8. Remove HTML Tags
    text = re.sub(r'<.*?>', '', text)

    # 9. Remove Mentions
    text = re.sub(r'@\w+', '', text)

    # 10. Remove Masked Information
    text = re.sub(r'\b[xX]{2,}\b', '[REDACTED]', text)

    # 11. Mask Potential Card and Account Numbers
    text = re.sub(r'\b(?:\d[ -]?){10,19}\b', '[REDACTED]', text)

    # 12. Mask Sensitive Codes
    text = re.sub(
        r'\b(OTP|PIN|CVV|password)\s*[:=]?\s*(?:is\s+)?\S+',
        r'\1 [REDACTED]',
        text,
        flags=re.IGNORECASE
    )

    # 13. Remove Isolated OCR Noise Lines
    text = re.sub(r'(?m)^\s*[a-zA-Z]\s*$', '', text)

    # 14. Remove Unwanted Symbols
    text = re.sub(r'[^a-zA-Z0-9\s.,!?%$:\-\[\]]', ' ', text)

    # 15. Remove Extra Spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text
