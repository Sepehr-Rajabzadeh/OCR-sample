#launches the OCRApp UI from uiOCR
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
import tkinter as tk
from uiOCR import OCRApp

def main():
    root = tk.Tk()
    app = OCRApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
