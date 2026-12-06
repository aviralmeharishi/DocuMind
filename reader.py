# Turns uploaded files into a list of pages: {"file": name, "page": n, "text": ...}
# Page numbers are kept so every answer can point to the exact page it came from.

import io
import re

import pdfplumber
from PIL import Image

try:
    import pytesseract
except ImportError:  # OCR is optional; the app still works for normal PDFs
    pytesseract = None


def ocr(image):
    if pytesseract is None:
        return ""
    try:
        return pytesseract.image_to_string(image)
    except Exception:
        return ""


def read_pdf(name, data):
    pages = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for n, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            # a scanned page has (almost) no text layer, so read it with OCR
            if len(text.strip()) < 20:
                text = ocr(page.to_image(resolution=200).original)
            # Indian govt PDFs draw ₹ with an old "Rupee" font that comes out as ` (as in "` 12 lakh")
            text = re.sub(r"`\s?(?=\d)", "₹", text)
            pages.append({"file": name, "page": n, "text": text})
    return pages


def read_docx(name, data):
    from docx import Document
    doc = Document(io.BytesIO(data))
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    # Word files have no fixed pages, so split into ~3000 character "pages"
    size = 3000
    return [{"file": name, "page": i // size + 1, "unit": "part", "text": text[i:i + size]}
            for i in range(0, len(text), size)]


def read_file(name, data):
    ext = name.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        pages = read_pdf(name, data)
    elif ext == "docx":
        pages = read_docx(name, data)
    elif ext in ("png", "jpg", "jpeg"):
        pages = [{"file": name, "page": 1, "text": ocr(Image.open(io.BytesIO(data)))}]
    elif ext in ("txt", "md"):
        pages = [{"file": name, "page": 1, "text": data.decode("utf-8", errors="ignore")}]
    else:
        pages = []
    # tidy the text: drop empty lines and extra spaces
    for p in pages:
        p["text"] = "\n".join(line.strip() for line in p["text"].splitlines() if line.strip())
    return [p for p in pages if p["text"]]
