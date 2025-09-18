import os
import sys
import logging
from typing import List, Tuple, Dict, Any, Optional, Union
from dataclasses import dataclass
from datetime import datetime
from PIL import Image
import numpy as np
import cv2
import pytesseract
from pytesseract import Output as PTOutput
import easyocr
from pdf2image import convert_from_path

logger = logging.getLogger("ocr_engine")
logger.setLevel(logging.INFO)
_handler = logging.StreamHandler(sys.stdout)
_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
if not logger.handlers:
    logger.addHandler(_handler)


# Data classes to represent OCR output at different levels (word, block, page)
@dataclass
class OCRWord:
    text: str
    bbox: Tuple[int, int, int, int]
    conf: Optional[float] = None

@dataclass
class OCRBlock:
    text: str
    bbox: Tuple[int, int, int, int]
    words: List[OCRWord]
    conf: Optional[float] = None

@dataclass
class OCRPage:
    page_number: int
    size: Tuple[int, int]
    full_text: str
    blocks: List[OCRBlock]


def _pil_to_cv2(img: Image.Image) -> np.ndarray:
    arr = np.array(img)
    if arr.ndim == 2:
        return arr
    if arr.shape[2] == 3:
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    return arr

def _cv2_to_pil(img: np.ndarray) -> Image.Image:
    if img.ndim == 2:
        return Image.fromarray(img)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

def _ensure_pil(image_or_path: Union[str, Image.Image]) -> Image.Image:
    if isinstance(image_or_path, Image.Image):
        return image_or_path
    return Image.open(image_or_path).convert("RGB")

# preprocessing pipeline
def preprocess_image(
    pil_image: Union[str, Image.Image],
    *,
    max_width: int = 1800,
    denoise: bool = True,
    apply_clahe: bool = True,
    binarize: bool = True,
    adaptive: bool = True,
    deskew: bool = True,
) -> Image.Image:
    pil = _ensure_pil(pil_image)
    img = _pil_to_cv2(pil)
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / w
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if apply_clahe:
        try:
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
        except Exception:
            pass
    if denoise:
        gray = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)
    if deskew:
        gray = _deskew(grayscale=gray)
    if binarize:
        if adaptive:
            try:
                gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 9)
            except Exception:
                _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return Image.fromarray(gray)

# auto deskew
def _deskew(grayscale: np.ndarray) -> np.ndarray:
    _, bw = cv2.threshold(grayscale, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw_inv = 255 - bw
    coords = cv2.findNonZero(bw_inv)
    if coords is None or len(coords) < 10:
        return grayscale
    rect = cv2.minAreaRect(coords)
    angle = rect[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) < 0.1:
        return grayscale
    (h, w) = grayscale.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(grayscale, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def available_backends() -> List[str]:
    return ["pytesseract", "easyocr"]

# pytesseract + block grouping
def _pytesseract_ocr(pil_img: Image.Image, lang: str = "eng", config: str = "") -> Tuple[str, List[OCRBlock]]:
    full_text = pytesseract.image_to_string(pil_img, lang=lang, config=config)
    data = pytesseract.image_to_data(pil_img, lang=lang, output_type=PTOutput.DICT, config=config)
    blocks: List[OCRBlock] = []
    n_boxes = len(data["level"])
    current_block_key = None
    current_words: List[OCRWord] = []
    current_block_texts: List[str] = []
    current_block_bbox = [10**9, 10**9, 0, 0]
    for i in range(n_boxes):
        text = data["text"][i].strip()
        if text == "":
            continue
        left = int(data["left"][i])
        top = int(data["top"][i])
        width = int(data["width"][i])
        height = int(data["height"][i])
        conf = float(data["conf"][i]) if data["conf"][i] not in ("-1", "") else None
        block_num = data["block_num"][i]
        if current_block_key is None:
            current_block_key = block_num
        if block_num != current_block_key:
            if current_words:
                bx = current_block_bbox
                bbox = (bx[0], bx[1], bx[2] - bx[0], bx[3] - bx[1])
                blocks.append(OCRBlock(text=" ".join(current_block_texts), bbox=bbox, words=current_words))
            current_words = []
            current_block_texts = []
            current_block_bbox = [10**9, 10**9, 0, 0]
            current_block_key = block_num
        current_words.append(OCRWord(text=text, bbox=(left, top, width, height), conf=conf))
        current_block_texts.append(text)
        minx = min(current_block_bbox[0], left)
        miny = min(current_block_bbox[1], top)
        maxx = max(current_block_bbox[2], left + width)
        maxy = max(current_block_bbox[3], top + height)
        current_block_bbox = [minx, miny, maxx, maxy]
    if current_words:
        bx = current_block_bbox
        bbox = (bx[0], bx[1], bx[2] - bx[0], bx[3] - bx[1])
        blocks.append(OCRBlock(text=" ".join(current_block_texts), bbox=bbox, words=current_words))
    return full_text, blocks


def _easyocr_ocr(pil_img: Image.Image, lang: str = "en") -> Tuple[str, List[OCRBlock]]:
    reader = easyocr.Reader([lang], gpu=False)
    img_arr = np.array(pil_img)
    results = reader.readtext(img_arr)
    blocks: List[OCRBlock] = []
    full_text_lines: List[str] = []
    for (bbox_pts, text, conf) in results:
        xs = [int(p[0]) for p in bbox_pts]
        ys = [int(p[1]) for p in bbox_pts]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        w, h = x_max - x_min, y_max - y_min
        word = OCRWord(text=text, bbox=(x_min, y_min, w, h), conf=float(conf))
        block = OCRBlock(text=text, bbox=(x_min, y_min, w, h), words=[word], conf=float(conf))
        blocks.append(block)
        full_text_lines.append(text)
    full_text = "\n".join(full_text_lines)
    return full_text, blocks

# main image OCR
def ocr_image(
    image_input: Union[str, Image.Image],
    *,
    backend: str = "auto",
    lang: str = "eng",
    preprocess: bool = True,
    preprocess_options: Optional[Dict[str, Any]] = None,
    pytess_config: str = "",
) -> OCRPage:
    preprocess_options = preprocess_options or {}
    pil = _ensure_pil(image_input)
    original_size = pil.size
    pil_for_ocr = pil
    if preprocess:
        pil_for_ocr = preprocess_image(pil, **preprocess_options)
    chosen = backend
    if backend == "auto":
        chosen = "pytesseract"
    if chosen == "pytesseract":
        full_text, blocks = _pytesseract_ocr(pil_for_ocr, lang=lang, config=pytess_config)
    elif chosen == "easyocr":
        full_text, blocks = _easyocr_ocr(pil_for_ocr, lang=lang)
    else:
        raise ValueError(f"Unknown backend '{backend}'")
    return OCRPage(page_number=1, size=original_size, full_text=full_text, blocks=blocks)

# pdf to images + OCR
def ocr_pdf(
    pdf_path: str,
    *,
    dpi: int = 300,
    backend: str = "auto",
    lang: str = "eng",
    preprocess: bool = True,
    preprocess_options: Optional[Dict[str, Any]] = None,
    pytess_config: str = "",
) -> List[OCRPage]:
    pil_pages = convert_from_path(pdf_path, dpi=dpi)
    pages: List[OCRPage] = []
    for i, pil in enumerate(pil_pages, start=1):
        page_result = ocr_image(
            pil,
            backend=backend,
            lang=lang,
            preprocess=preprocess,
            preprocess_options=preprocess_options,
            pytess_config=pytess_config,
        )
        page_result.page_number = i
        pages.append(page_result)
    return pages

# save results
def save_pages_as_txt(pages: List[OCRPage], out_dir: str, base_name: str = "output", combine: bool = False) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    written = []
    if combine:
        out_file = os.path.join(out_dir, f"{base_name}.txt")
        with open(out_file, "w", encoding="utf-8") as f:
            for p in pages:
                f.write(f"--- PAGE {p.page_number} ---\n")
                f.write(p.full_text or "")
                f.write("\n\n")
        written.append(out_file)
    else:
        for p in pages:
            out_file = os.path.join(out_dir, f"{base_name}_page_{p.page_number}.txt")
            with open(out_file, "w", encoding="utf-8") as f:
                f.write(p.full_text or "")
            written.append(out_file)
    return written


def _cli_main(argv: Optional[List[str]] = None) -> int:
    import argparse
    argv = argv if argv is not None else sys.argv[1:]
    parser = argparse.ArgumentParser(description="OCR Engine CLI — extract text from image or PDF")
    parser.add_argument("input", help="Path to image or PDF")
    parser.add_argument("--backend", default="auto", choices=["auto", "pytesseract", "easyocr"])
    parser.add_argument("--outdir", default="ocr_output")
    parser.add_argument("--combine", action="store_true")
    parser.add_argument("--no-preprocess", dest="preprocess", action="store_false")
    parser.add_argument("--dpi", type=int, default=300, help="PDF DPI (if input is PDF)")
    parser.add_argument("--lang", default="eng")
    args = parser.parse_args(argv)
    path = args.input
    if not os.path.exists(path):
        logger.error("Input not found: %s", path)
        return 2
    pages: List[OCRPage]
    if path.lower().endswith(".pdf"):
        pages = ocr_pdf(path, dpi=args.dpi, backend=args.backend, preprocess=args.preprocess, lang=args.lang)
    else:
        page = ocr_image(path, backend=args.backend, preprocess=args.preprocess, lang=args.lang)
        pages = [page]
    out_files = save_pages_as_txt(pages, args.outdir, base_name=os.path.splitext(os.path.basename(path))[0], combine=args.combine)
    logger.info("Wrote %d files to %s", len(out_files), args.outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
