"""Size-limited validated uploads and page-preserving PDF/DOCX/TXT parsing."""
from __future__ import annotations

import io
import hashlib
import json
import re
import tempfile
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Lock
from typing import Protocol


from fastapi import HTTPException, UploadFile
from structlog import get_logger

from app.config.config import Settings
from app.utils.custom_logger import LOGGER_NAME

SUPPORTED = {".pdf", ".docx", ".txt"}
PDF_PARSE_LOCK = Lock()
logger = get_logger(LOGGER_NAME)


class Embedder(Protocol):
    """Protocol for document and query vector-generation providers."""
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Creates embedding vectors for a list of document passages."""
        ...
    def embed_query(self, text: str) -> list[float]:
        """Creates an embedding vector for one search query."""
        ...


def make_embedder(settings: Settings) -> Embedder:
    """Builds the OpenAI embedding client used for indexing and search."""
    from langchain_openai import OpenAIEmbeddings

    # Chunks are far below the model's 8,191-token limit, so skip tiktoken's
    # client-side length check and its one-time encoding download.
    return OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        dimensions=settings.openai_embedding_dimensions,
        api_key=settings.openai_api_key,
        timeout=settings.model_timeout_seconds,
        max_retries=settings.model_max_retries,
        check_embedding_ctx_length=False,
    )


@dataclass(frozen=True)
class Page:
    """Extracted text and number for one source page."""
    number: int
    text: str


@dataclass(frozen=True)
class ParsedDocument:
    """Validated filename, original bytes, and extracted pages."""
    filename: str
    content: bytes
    pages: list[Page]


def clean_filename(filename: str | None) -> str:
    """Rejects unsafe or invalid upload names."""
    if not filename:
        raise HTTPException(status_code=400, detail="Filename is required")
    # Windows path separators are also invalid even on Linux.
    if filename != Path(filename).name or "\\" in filename or filename.startswith("."):
        raise HTTPException(status_code=400, detail="Invalid filename")
    if len(filename) > 150 or not re.fullmatch(r"[\w .()\-]+", filename, re.UNICODE):
        raise HTTPException(status_code=400, detail="Invalid filename")
    return filename


async def read_upload_bytes(upload: UploadFile, settings: Settings) -> tuple[str, bytes]:
    """Reads bounded upload bytes and validates the name, size, and file type."""
    name = clean_filename(upload.filename)
    max_bytes = settings.max_upload_mb * 1024 * 1024
    # Read at most max_bytes+1, rather than trusting Content-Length.
    raw = await upload.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.max_upload_mb} MB")
    validate_file_type(name, raw)
    return name, raw


def validate_file_type(name: str, content: bytes) -> str:
    """Validates file type."""
    extension = Path(name).suffix.lower()
    if extension not in SUPPORTED:
        raise HTTPException(status_code=415, detail="Supported extensions: .pdf, .docx, .txt")
    if not content:
        raise HTTPException(status_code=400, detail="Empty document")
    return extension


def parse_bytes(filename: str, content: bytes, settings: Settings) -> ParsedDocument:
    """Extracts page-aware text from validated PDF, DOCX, or UTF-8 TXT bytes."""
    name = clean_filename(filename)
    extension = validate_file_type(name, content)
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large")

    pages: list[Page]
    try:
        if extension == ".pdf":
            if not content.startswith(b"%PDF-"):
                raise HTTPException(422, "The file does not have a valid PDF header.")
            import fitz
            # PyMuPDF does not support concurrent use from multiple threads.
            with PDF_PARSE_LOCK, fitz.open(stream=content, filetype="pdf") as pdf:
                if pdf.is_encrypted:
                    raise HTTPException(422, "Password-protected PDFs are not supported.")
                if len(pdf) > settings.max_pages:
                    raise HTTPException(status_code=413, detail="Too many PDF pages")
                pages = []
                extracted_chars = 0
                for number, page in enumerate(pdf, start=1):
                    text = (page.get_text("text") or "").strip()
                    extracted_chars += len(text)
                    if extracted_chars > settings.max_extracted_chars:
                        raise HTTPException(413, f"Extracted text exceeds {settings.max_extracted_chars:,} characters")
                    pages.append(Page(number, text))
        elif extension == ".docx":
            if not zipfile.is_zipfile(io.BytesIO(content)):
                raise HTTPException(422, "The file is not a valid DOCX archive.")
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                if "word/document.xml" not in z.namelist():
                    raise HTTPException(422, "The DOCX archive is missing its document content.")
                # Prevent archive bombs before allowing extraction through docx2txt.
                if sum(m.file_size for m in z.infolist()) > settings.max_upload_mb * 1024 * 1024 * 5:
                    raise HTTPException(422, "The DOCX archive exceeds the size limit after extraction.")
            import docx2txt
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "input.docx"
                path.write_bytes(content)
                pages = [Page(1, docx2txt.process(str(path)).strip())]
        else:
            text = content.decode("utf-8-sig")
            if "\x00" in text:
                raise HTTPException(422, "The TXT file contains binary data.")
            pages = [Page(1, text.strip())]
    except HTTPException:
        raise
    except (ValueError, RuntimeError, OSError, zipfile.BadZipFile) as exc:
        detail = f"Could not read the {extension} file. Check that it opens correctly."
        if extension == ".txt" and isinstance(exc, UnicodeError):
            detail = "The TXT file could not be decoded. Save it as UTF-8 and try again."
        raise HTTPException(422, detail) from exc
    if not any(page.text for page in pages):
        raise HTTPException(status_code=422, detail="No extractable text; scanned PDF needs OCR")
    if sum(len(page.text) for page in pages) > settings.max_extracted_chars:
        raise HTTPException(
            status_code=413,
            detail=f"Extracted text exceeds {settings.max_extracted_chars:,} characters",
        )
    return ParsedDocument(filename=name, content=content, pages=pages)


def chunk_pages(doc: ParsedDocument, chunk_size: int, overlap: int) -> list[dict]:
    """Splits text into overlapping chunks while retaining page references."""
    chunks: list[dict] = []
    for page in doc.pages:
        text = page.text
        if not text:
            continue
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            # Prefer whitespace boundary for readable citations, without stalling progress.
            if end < len(text):
                boundary = text.rfind(" ", max(start + chunk_size // 2, end - 80), end)
                if boundary > start:
                    end = boundary
            piece = text[start:end].strip()
            if piece:
                chunks.append({"document": doc.filename, "page": page.number, "text": piece})
            if end >= len(text):
                break
            start = max(start + 1, end - overlap)
    return chunks


class DocumentIngestionService:
    """Parse and validate files from the configured server dataset."""

    def __init__(self, settings: Settings):
        """Initializes DocumentIngestionService and stores its dependencies, settings, and runtime state."""
        self.settings = settings

    def dataset_files(self) -> list[Path]:
        """Finds supported files in the configured dataset directory."""
        dataset_dir = self.settings.dataset_dir
        if not dataset_dir.is_dir():
            raise HTTPException(status_code=404, detail="Dataset folder is not available")

        files = sorted(
            path
            for path in dataset_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED
        )
        if not files:
            raise HTTPException(
                status_code=404,
                detail="No PDF, DOCX, or TXT files found in the dataset folder",
            )
        if len(files) > self.settings.max_dataset_files:
            raise HTTPException(
                status_code=400,
                detail=f"Dataset contains more than {self.settings.max_dataset_files} supported files",
            )
        return files

    def dataset_snapshot(self) -> tuple[str, set[tuple[str, str]]]:
        """Identify the current dataset without parsing or generating embeddings."""
        entries = []
        documents = set()
        limit = self.settings.max_dataset_file_mb * 1024 * 1024
        for path in self.dataset_files():
            relative_path = path.relative_to(self.settings.dataset_dir).as_posix()
            try:
                stat = path.stat()
                if stat.st_size > limit:
                    entries.append((relative_path, "oversized", stat.st_size, stat.st_mtime_ns))
                    continue
                with path.open("rb") as file:
                    digest = hashlib.file_digest(file, "sha256").hexdigest()
            except OSError:
                entries.append((relative_path, "unreadable"))
                continue
            entries.append((relative_path, digest))
            documents.add((path.name, digest))

        profile = (
            self.settings.chunk_size,
            self.settings.chunk_overlap,
            self.settings.max_dataset_file_mb,
            self.settings.max_dataset_pages,
            self.settings.max_dataset_extracted_chars,
        )
        key = hashlib.sha256(json.dumps([profile, entries]).encode()).hexdigest()
        return key, documents

    def load_dataset(self) -> tuple[list[ParsedDocument], list[dict[str, str]], int]:
        """Parses dataset files and records any skipped files."""
        dataset_dir = self.settings.dataset_dir
        files = self.dataset_files()
        logger.info("dataset_files_found", message="Found files in the server dataset. Reading them for indexing.", files=len(files))

        dataset_settings = replace(
            self.settings,
            max_upload_mb=self.settings.max_dataset_file_mb,
            max_pages=self.settings.max_dataset_pages,
            max_extracted_chars=self.settings.max_dataset_extracted_chars,
        )
        documents: list[ParsedDocument] = []
        skipped: list[dict[str, str]] = []
        for path in files:
            relative_name = path.relative_to(dataset_dir).as_posix()
            try:
                if path.stat().st_size > dataset_settings.max_upload_mb * 1024 * 1024:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds {dataset_settings.max_upload_mb} MB",
                    )
                documents.append(
                    parse_bytes(path.name, path.read_bytes(), dataset_settings)
                )
            except (HTTPException, OSError) as exc:
                detail = exc.detail if isinstance(exc, HTTPException) else "Could not read the file from disk."
                skipped.append({"file": relative_name, "reason": str(detail)})
                logger.warning("dataset_file_skipped", message="Skipped a server dataset file.", file=relative_name, reason=detail)

        if not documents:
            raise HTTPException(
                status_code=422,
                detail="Dataset files were found, but none could be processed",
            )
        return documents, skipped, len(files)
