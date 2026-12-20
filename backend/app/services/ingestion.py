"""Document ingestion, PDF page extraction, section detection, and recursive chunking."""

from datetime import datetime, timezone
import hashlib
import io
import re
from pathlib import Path
from pypdf import PdfReader

from app.core.config import settings
from app.models.schemas import DocumentChunk, DocumentInfo


SECTION_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{3,85}|#{1,3}\s+[^\n]{3,85}|[A-Z][A-Z\s&/\-]{5,65})$"
)


def estimate_tokens(text: str) -> int:
    """Fast approximate token count (~1.3x whitespace words)."""
    words = re.findall(r"\S+", text)
    return max(1, int(round(len(words) * 1.3)))


def _clean_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _detect_section_title(page_text: str, fallback: str) -> str:
    for line in page_text.splitlines():
        candidate = line.strip()
        if not candidate or len(candidate) < 4:
            continue
        if SECTION_HEADING_RE.match(candidate):
            return candidate.lstrip("#").strip()[:90]
    return fallback


def _split_sentences(text: str) -> list[str]:
    """Re-join wrapped PDF lines within paragraphs, then split into clean sentences."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    paragraphs: list[str] = []
    buf: list[str] = []

    for line in lines:
        is_heading = bool(SECTION_HEADING_RE.match(line))
        if is_heading:
            if buf:
                paragraphs.append(" ".join(buf))
                buf = []
            paragraphs.append(line)
            continue

        buf.append(line)
        # Flush paragraph when a line clearly ends a block or table row with short trailing text
        if line.endswith((".", "!", "?")) and len(" ".join(buf)) > 260:
            paragraphs.append(" ".join(buf))
            buf = []

    if buf:
        paragraphs.append(" ".join(buf))

    units: list[str] = []
    for para in paragraphs:
        if SECTION_HEADING_RE.match(para):
            units.append(para)
            continue
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", para)
        for part in parts:
            part = part.strip()
            if part:
                units.append(part)
    return units


def chunk_page_text(
    doc_id: str,
    filename: str,
    page_number: int,
    page_text: str,
    default_section: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[DocumentChunk]:
    """Structure-aware recursive chunker preserving page numbers and section headings."""
    max_chars = chunk_size or settings.chunk_size
    overlap_chars = chunk_overlap or settings.chunk_overlap

    cleaned = _clean_text(page_text)
    if not cleaned:
        return []

    section_title = _detect_section_title(cleaned, default_section)
    units = _split_sentences(cleaned)

    chunks: list[DocumentChunk] = []
    current_units: list[str] = []
    current_len = 0
    chunk_idx = 0
    running_offset = 0

    def flush_chunk(unit_list: list[str], idx: int, start_offset: int) -> DocumentChunk:
        body = " ".join(unit_list).strip()
        # Check if first line inside chunk is a sharper section header
        local_section = section_title
        if unit_list and SECTION_HEADING_RE.match(unit_list[0].strip()):
            local_section = unit_list[0].strip().lstrip("#").strip()[:90]
        return DocumentChunk(
            chunk_id=f"{doc_id}-p{page_number}-c{idx}",
            doc_id=doc_id,
            filename=filename,
            page_number=page_number,
            section_title=local_section,
            text=body,
            token_count=estimate_tokens(body),
            char_start=start_offset,
            char_end=start_offset + len(body),
        )

    for unit in units:
        unit_len = len(unit) + 1
        if current_units and current_len + unit_len > max_chars:
            chunks.append(flush_chunk(current_units, chunk_idx, running_offset))
            chunk_idx += 1

            # Build overlap tail from the end of current_units
            overlap_units: list[str] = []
            overlap_len = 0
            for prev in reversed(current_units):
                if overlap_len + len(prev) > overlap_chars and overlap_units:
                    break
                overlap_units.insert(0, prev)
                overlap_len += len(prev) + 1

            running_offset += max(0, current_len - overlap_len)
            current_units = overlap_units
            current_len = sum(len(u) + 1 for u in current_units)

        current_units.append(unit)
        current_len += unit_len

    if current_units:
        chunks.append(flush_chunk(current_units, chunk_idx, running_offset))

    return chunks


def extract_pages_from_bytes(filename: str, content: bytes) -> tuple[str, list[tuple[int, str]]]:
    """Extract (file_type, [(page_number, text), ...]) from PDF, TXT, or Markdown bytes."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            pages.append((idx, text))
        return "pdf", pages
    elif ext in {".txt", ".md", ".markdown"}:
        decoded = content.decode("utf-8", errors="ignore")
        # Split markdown/text into logical pages (~2200 chars or explicit page breaks)
        raw_sections = re.split(r"\f|\n---\n", decoded)
        pages = [(idx, sec) for idx, sec in enumerate(raw_sections, start=1) if sec.strip()]
        if not pages:
            pages = [(1, decoded)]
        return ext.lstrip("."), pages
    else:
        raise ValueError(f"Unsupported file format '{ext}'. Please upload PDF, TXT, or Markdown (.md) files.")


def ingest_document_bytes(
    filename: str,
    content: bytes,
    is_sample: bool = False,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> tuple[DocumentInfo, list[DocumentChunk]]:
    """Parse and chunk a document into DocumentInfo + list[DocumentChunk]."""
    file_type, pages = extract_pages_from_bytes(filename, content)
    digest = hashlib.sha256(f"{filename}:{len(content)}".encode("utf-8")).hexdigest()[:12]
    doc_id = f"doc-{digest}"

    all_chunks: list[DocumentChunk] = []
    last_section = Path(filename).stem.replace("_", " ")

    for page_num, page_text in pages:
        page_chunks = chunk_page_text(
            doc_id=doc_id,
            filename=filename,
            page_number=page_num,
            page_text=page_text,
            default_section=last_section,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if page_chunks:
            last_section = page_chunks[-1].section_title
            all_chunks.extend(page_chunks)

    if not all_chunks:
        raise ValueError(f"No extractable text found in '{filename}'.")

    doc_info = DocumentInfo(
        doc_id=doc_id,
        filename=filename,
        file_type=file_type,
        page_count=len(pages),
        chunk_count=len(all_chunks),
        total_tokens=sum(c.token_count for c in all_chunks),
        uploaded_at=datetime.now(timezone.utc).isoformat(),
        is_sample=is_sample,
    )
    return doc_info, all_chunks
