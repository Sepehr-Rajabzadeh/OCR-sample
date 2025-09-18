# OCR Demo Application

A basic OCR demo project demonstrating text extraction from images and PDFs using Python.  
This project includes a simple GUI for selecting files, running OCR, and saving extracted text.

## Project Structure

Main.py # Entry point, launches the GUI
uiOCR.py # GUI code for file selection, OCR execution, and text display
OCR_Engine.py # Core OCR engine supporting Tesseract and EasyOCR, with preprocessing
pycache/

markdown
Copy code

## Features

- Extract text from images (`png`, `jpg`, `jpeg`, `bmp`) and PDFs.
- Supports preprocessing: resizing, denoising, deskewing, binarization.
- Two OCR backends: 
  - **pytesseract** (requires Tesseract installation)
  - **EasyOCR** (pure Python)
- GUI interface for simple usage:
  - Select file
  - Run OCR
  - Display extracted text
  - Save text to `.txt`

## Requirements

Install dependencies with pip:

```bash
pip install Pillow numpy opencv-python pytesseract easyocr pdf2image
Note: Tesseract OCR must be installed and correctly configured if using pytesseract.

Usage
Run the application:

bash
Copy code
python Main.py
Steps:

Select an image or PDF file.

Click Run OCR to extract text.

Text will appear in the GUI.

Click Save Text to export the content to a .txt file.

Limitations
This is a demo version, not production-ready.

OCR accuracy depends on image quality and preprocessing.

Tesseract backend requires proper installation and language data