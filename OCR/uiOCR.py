import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
from typing import Optional
import traceback

from OCR_Engine import ocr_image, ocr_pdf, OCRPage


class OCRApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("OCR Application")
        self.root.geometry("800x600")

        # File selection
        self.file_frame = tk.Frame(root)
        self.file_frame.pack(pady=10, fill="x", padx=10)
        self.select_btn = tk.Button(self.file_frame, text="Select File", command=self.select_file)
        self.select_btn.pack(side="left")
        self.file_label = tk.Label(self.file_frame, text="No file selected", anchor="w")
        self.file_label.pack(side="left", padx=10, fill="x", expand=True)

        # Run OCR
        self.run_btn = tk.Button(root, text="Run OCR", command=self.run_ocr_thread)
        self.run_btn.pack(pady=5)

        # Status label
        self.status_label = tk.Label(root, text="", anchor="w")
        self.status_label.pack(fill="x", padx=10)

        # Textbox for OCR output
        self.textbox = scrolledtext.ScrolledText(root, wrap="word", state="disabled")
        self.textbox.pack(fill="both", expand=True, padx=10, pady=10)

        # Save button
        self.save_btn = tk.Button(root, text="Save Text", command=self.save_text)
        self.save_btn.pack(pady=5)

        self.file_path: Optional[str] = None

    def select_file(self):
        # Open file dialog (images or PDFs)
        path = filedialog.askopenfilename(
            filetypes=[("Images and PDF", "*.png *.jpg *.jpeg *.bmp *.pdf"), ("All files", "*.*")]
        )
        if path:
            self.file_path = path
            self.file_label.config(text=os.path.basename(path))

    def run_ocr_thread(self):
        # Run OCR in a thread to keep UI responsive
        if not self.file_path:
            messagebox.showwarning("Warning", "No file selected.")
            return
        self.run_btn.config(state="disabled")
        self.status_label.config(text="Processing...")
        thread = threading.Thread(target=self.run_ocr, daemon=True)
        thread.start()

    def run_ocr(self):
        try:
            # OCR for PDF or single image
            if self.file_path.lower().endswith(".pdf"):
                pages = ocr_pdf(self.file_path)
            else:
                pages = [ocr_image(self.file_path)]
            full_text = "\n\n".join([p.full_text for p in pages])
            self.display_text(full_text)
            self.status_label.config(text=f"OCR completed. {len(pages)} page(s) processed.")
        except Exception as e:
            self.status_label.config(text=f"Error: {e}")
            print("=== OCR ERROR ===")
            traceback.print_exc()
        finally:
            self.run_btn.config(state="normal")

    def display_text(self, text: str):
        # Insert OCR text into readonly textbox
        self.textbox.config(state="normal")
        self.textbox.delete("1.0", tk.END)
        self.textbox.insert(tk.END, text)
        self.textbox.config(state="disabled")

    def save_text(self):
        # Save extracted text to file
        text = self.textbox.get("1.0", tk.END).strip()
        if not text:
            messagebox.showinfo("Info", "No text to save.")
            return
        save_path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text files", "*.txt")])
        if save_path:
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(text)
            messagebox.showinfo("Info", f"Text saved to {save_path}")


if __name__ == "__main__":
    root = tk.Tk()
    app = OCRApp(root)
    root.mainloop()
