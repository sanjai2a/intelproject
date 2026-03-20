# Legislative Brief Studio

## Overview
Legislative Brief Studio is a Flask web application for analyzing PDF documents such as legal, policy, or research files. The app extracts text, creates a concise brief, identifies key terms, and shows measurable token compression.

## Problem Statement
Large documents are hard to review manually because they are long, dense, and time-consuming. The main challenges are:
- understanding the document quickly,
- extracting important points and keywords,
- and measuring how much the content can be compressed without losing the core meaning.

## How the Problem is Solved
This project solves the problem with an NLP pipeline:
1. Upload PDF and extract text from all pages.
2. Clean and normalize text.
3. Split into sentences and chunk for large-document handling.
4. Generate summary using BART (`facebook/bart-large-cnn`) when available.
5. Use extractive fallback summarization when model runtime is unavailable.
6. Extract key terms with stopword filtering + frequency ranking.
7. Compute token statistics and compression percentage.

## What is Used
### Backend
- Python
- Flask
- Transformers (Hugging Face)
- NLTK
- PyPDF2

### NLP / AI Techniques
- Sentence tokenization
- Chunk-wise summarization
- Transformer summarization (BART)
- Extractive fallback summarization
- Frequency-based keyword extraction
- Token compression analysis

### Frontend
- HTML
- Bootstrap 5
- Vanilla JavaScript (Fetch API)

## Features
- PDF upload and parsing
- Policy brief generation
- Headline extraction from summary
- Summary points list
- Key terms extraction
- Token metrics:
  - source tokens
  - brief tokens
  - tokens saved
  - compression percentage
- System mode display (pipeline / fallback)

## Requirements
Before running, make sure you have:
- Python 3.10+ (recommended)
- pip
- Internet connection for first-time model/tokenizer downloads
- Optional but recommended: PyTorch for full transformer summarization

Python packages (installed via `requirements.txt`):
- flask
- transformers>=4.40,<5.0
- torch
- nltk
- PyPDF2

## Installation and Run
1. Open terminal in this project folder.
2. Install dependencies:
   - `pip install --upgrade -r requirements.txt`
3. Start the app:
   - `python app.py`
4. Open in browser:
   - `http://127.0.0.1:5000`

## Output Structure
Response from `/upload_pdf` is organized into three groups:

### `document_profile`
- `source_tokens`
- `brief_tokens`
- `tokens_saved`
- `compression_percent`

### `insights`
- `headline`
- `policy_brief`
- `summary_points`
- `key_terms`

### `system`
- `summarization_mode`
- `model`
- `warning`
- `note`

## Notes
- If PyTorch is missing, the app still works using lightweight fallback summary mode.
- For best summary quality, keep PyTorch installed and allow first-time model download to complete.

## API Endpoint
### `POST /upload_pdf`
- Content type: `multipart/form-data`
- Required field: `file` (PDF)

Example request using curl:
```bash
curl -X POST "http://127.0.0.1:5000/upload_pdf" \
   -F "file=@sample.pdf"
```

## Troubleshooting
- If NLTK data is missing on first run, keep internet enabled and restart once.
- If summary quality is basic, verify `torch` is installed so transformer mode can run.
- If a PDF returns empty text, try a text-based PDF (not a scanned image-only PDF).
