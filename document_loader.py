"""
document_loader.py
==================
Handles discovering and reading documents from an external folder.

Supported formats:
  - .txt  (always supported, mandatory)
  - .csv  (reads all text columns, joined with spaces)
  - .pdf  (requires PyPDF2)

Design:
  - Files are discovered with os.walk so sub-folders are also scanned.
  - Each file gets a document ID like "d1", "d2", ... sorted naturally
    by filename so IDs are deterministic (doc2.txt precedes doc10.txt).
  - Unsupported file types are skipped with a warning message.
  - Empty documents are skipped with a warning.
  - Unreadable files produce a warning but do not crash the program.
"""

import os


# ── helpers ──────────────────────────────────────────────────────────────────

def _read_txt(filepath: str) -> str:
    """Read a plain-text file and return its content."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def _read_csv(filepath: str) -> str:
    """
    Read a CSV file and return all text cells joined into a single string.
    Requires the csv module from the standard library (no extra install needed).
    """
    import csv
    parts = []
    with open(filepath, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            parts.extend(row)
    return " ".join(parts)


def _read_pdf(filepath: str) -> str:
    """
    Read a PDF file using PyPDF2 and return extracted text.
    If PyPDF2 is not installed, raises ImportError with a helpful message.
    """
    try:
        import PyPDF2
    except ImportError:
        raise ImportError(
            "PyPDF2 is required to read PDF files. "
            "Install it with:  pip install PyPDF2"
        )
    text_parts = []
    with open(filepath, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


# Map file extension → reader function
_READERS = {
    ".txt": _read_txt,
    ".csv": _read_csv,
    ".pdf": _read_pdf,
}


# ── public API ────────────────────────────────────────────────────────────────

def load_documents(folder_path: str) -> tuple[dict, list, list]:
    """
    Load all supported documents from a folder.

    Parameters
    ----------
    folder_path : str
        Absolute or relative path to the folder containing documents.

    Returns
    -------
    documents : dict  {doc_id: text}
        Successfully loaded documents.
    warnings : list of str
        Non-fatal issues (skipped files, empty docs, etc.).
    errors : list of str
        Fatal problems per file (but other files still processed).
    """
    documents = {}
    warnings = []
    errors = []

    # Validate folder
    if not folder_path or not folder_path.strip():
        errors.append("No folder path provided.")
        return documents, warnings, errors

    folder_path = folder_path.strip()

    if not os.path.exists(folder_path):
        errors.append(f"Folder not found: '{folder_path}'")
        return documents, warnings, errors

    if not os.path.isdir(folder_path):
        errors.append(f"Path is not a folder: '{folder_path}'")
        return documents, warnings, errors

    # Collect all files recursively, sort for deterministic IDs
    # Use natural/numeric sort so doc2.txt < doc10.txt (not ASCII order)
    import re as _re

    def _natural_sort_key(path):
        """
        Natural sort key: splits on digit runs so that numeric parts
        compare as integers.  'doc2.txt' sorts before 'doc10.txt'.
        """
        basename = os.path.basename(path).lower()
        parts = _re.split(r'(\d+)', basename)
        return [int(p) if p.isdigit() else p for p in parts]

    all_files = []
    for root, _dirs, files in os.walk(folder_path):
        for filename in files:
            all_files.append(os.path.join(root, filename))
    all_files.sort(key=_natural_sort_key)

    if not all_files:
        warnings.append("The folder is empty — no files found.")
        return documents, warnings, errors

    doc_counter = 1

    for filepath in all_files:
        _, ext = os.path.splitext(filepath)
        ext = ext.lower()

        # Skip unsupported file types
        if ext not in _READERS:
            warnings.append(
                f"Skipped '{os.path.basename(filepath)}' "
                f"(unsupported type '{ext}'). "
                f"Supported: {', '.join(_READERS.keys())}"
            )
            continue

        # Try to read the file
        try:
            reader_fn = _READERS[ext]
            text = reader_fn(filepath)
        except Exception as exc:
            errors.append(
                f"Could not read '{os.path.basename(filepath)}': {exc}"
            )
            continue

        # Skip empty documents
        if not text or not text.strip():
            warnings.append(
                f"Skipped '{os.path.basename(filepath)}' — document is empty."
            )
            continue

        doc_id = f"d{doc_counter}"
        documents[doc_id] = {
            "text": text,
            "filename": os.path.basename(filepath),
            "filepath": filepath,
        }
        doc_counter += 1

    if not documents:
        warnings.append(
            "No documents were successfully loaded from the folder. "
            "Check that the folder contains non-empty supported files."
        )

    return documents, warnings, errors


def get_doc_texts(documents: dict) -> dict:
    """
    Extract just the text content from the documents dict.

    Parameters
    ----------
    documents : dict  {doc_id: {"text": ..., "filename": ..., "filepath": ...}}

    Returns
    -------
    dict  {doc_id: text_string}
    """
    return {doc_id: info["text"] for doc_id, info in documents.items()}
