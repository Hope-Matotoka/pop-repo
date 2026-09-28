# POP Verifier

A simple Cybersecurity and Digital Forensics web app for screening proof-of-payment screenshots and PDFs.

## Checks
- Error Level Analysis (ELA)
- Basic image/PDF metadata
- OCR text extraction

The result is a forensic screening signal. It does not prove that a bank transaction occurred.

## 1. Start the backend

Open CMD inside `backend`:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Keep this terminal open.

## 2. Start the frontend

Open a second CMD inside `frontend`:

```bat
python -m http.server 5500
```

Open:

`http://127.0.0.1:5500`

Do not run `app.js` with Node. It is browser JavaScript.

## 3. OCR

The Python package `pytesseract` needs the Tesseract program installed on Windows. Test it with:

```bat
tesseract --version
```

## Supported files

JPG, PNG, WEBP and PDF. Maximum size: 10MB.
