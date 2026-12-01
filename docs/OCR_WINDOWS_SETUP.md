# Windows OCR Setup Guide (Tesseract + Poppler)

To enable Optical Character Recognition (OCR) for scanned, image-only PDF resumes (triggered automatically by `ResumeParserService` when selectable PDF text has fewer than 50 characters), install **Tesseract OCR** and **Poppler** on Windows:

## 1. Install Tesseract OCR
1. Download the official Windows installer from the UB Mannheim repository:
   https://github.com/UB-Mannheim/tesseract/wiki
2. Run the installer (`tesseract-ocr-w64-setup-*.exe`) and install to the default path:
   `C:\Program Files\Tesseract-OCR`
3. Add `C:\Program Files\Tesseract-OCR` to your Windows System `PATH` environment variable.
4. Verify in PowerShell / Command Prompt:
   ```powershell
   tesseract --version
   ```

## 2. Install Poppler (required by `pdf2image`)
1. Download the latest Windows release archive from:
   https://github.com/oschwartz10612/poppler-windows/releases
2. Extract to `C:\poppler` (containing `Library\bin\pdftoppm.exe`).
3. Add `C:\poppler\Library\bin` to your Windows System `PATH`.
4. Verify:
   ```powershell
   pdftoppm -v
   ```

## 3. Behavior When OCR Binaries Are Absent
If Tesseract or Poppler is not installed, the backend logs a `WARNING` and degrades gracefully without crashing, and the OCR integration test (`test_resume_parser_scanned_pdf_ocr`) is automatically skipped via `pytest.mark.skipif`.
