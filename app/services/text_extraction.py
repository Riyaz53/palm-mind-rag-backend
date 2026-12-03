"""
Turns an uploaded .pdf or .txt file into plain text.
"""

import io
import re
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.core.exceptions import BadRequestError, UnsupportedFileError

SUPPORTED_EXTENSIONS = (".pdf", ".txt")


def get_extension(filename: str) -> str:
    """'Report.PDF' -> '.pdf'. Raises if the type is not supported."""
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileError("Only .pdf and .txt files are supported")
    return extension


def extract_text(filename: str, data: bytes) -> str:
    """Read the text out of the file and tidy up the whitespace."""
    extension = get_extension(filename)
    raw_text = _read_pdf(data) if extension == ".pdf" else _read_txt(data)
    return clean_text(raw_text)


def _read_pdf(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise BadRequestError("Password-protected PDFs are not supported")
        # extract_text() returns "" for pages that are only images (scanned pages)
        pages = [page.extract_text() or "" for page in reader.pages]
    except PdfReadError as exc:
        raise BadRequestError("The PDF file is damaged or not a real PDF") from exc
    # A blank line between pages so a sentence doesn't run across two pages
    return "\n\n".join(pages)


def _read_txt(data: bytes) -> str:
    # Most text files are UTF-8. "utf-8-sig" also removes the hidden BOM
    # character Windows Notepad sometimes adds. Old files may be Latin-1,
    # which can decode any byte, so it is a safe fallback.
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def clean_text(text: str) -> str:
    """
    Normalise whitespace so chunk sizes are honest and embeddings
    aren't wasted on runs of spaces:
      - Windows line endings -> \\n
      - many spaces/tabs -> one space
      - 3+ line breaks -> one blank line (keeps paragraph breaks)
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
