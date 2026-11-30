"""Turn an uploaded PDF or text file into plain text."""
from __future__ import annotations

from pathlib import Path


def read_text(path_or_bytes, filename: str = "") -> str:
    """Accept a path, or raw bytes plus the original filename."""
    if isinstance(path_or_bytes, (str, Path)):
        path = Path(path_or_bytes)
        data, filename = path.read_bytes(), path.name
    else:
        data = path_or_bytes
    if filename.lower().endswith(".pdf"):
        import pymupdf

        with pymupdf.open(stream=data, filetype="pdf") as doc:
            return "\n".join(page.get_text() for page in doc)
    return data.decode("utf-8", errors="replace")
