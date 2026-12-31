"""Walk a folder, parse files by type, emit normalized Spans, buffer to ~token-bounded chunks.

The ingest pipeline consumes the `Buffer` stream from `buffer_spans` and feeds
each buffer's text to the LLM extractor. Span boundaries respect document section structure
(markdown headings, PDF pages) so the extracted propositions stay localized.
"""

from __future__ import annotations

import hashlib
import io
import os
import stat
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from markdown_it import MarkdownIt
from pypdf import PdfReader

# Rough estimator: characters per token. Used only for buffer sizing; the LLM
# never sees this number, so over/under-estimating by ~25% is fine. Real token
# counting via tiktoken would add a dep cost we don't need yet.
#
# Caveats (not a bug, just an FYI for tuners):
# - Source code tokenizes at ~3 chars/token, so code-heavy buffers under-estimate.
# - PDF extraction with mangled whitespace can over-pack characters.
# - Asian-language docs run ~1-2 chars/token.
# Buffers may therefore be up to ~2x the configured max_tokens for code/PDF
# content. Still safely under any modern LLM context window.
_TOKEN_APPROX = 4

# Width of the section columns in schema.sql.
_MAX_SECTION_PATH = 1024


@dataclass(slots=True)
class Span:
    doc_id: str
    section_path: str
    text: str
    span_id: str = ""

    @property
    def hash(self) -> str:
        """Stable content hash. Used by the IngestLedger to skip unchanged spans.

        Deliberately keyed on doc_id + section_path + text (not span_id), so a
        re-walk of the same folder produces the same hash for the same content
        even if span_id assignment changes.
        """
        h = hashlib.sha256()
        h.update(self.doc_id.encode())
        h.update(b"\x00")
        h.update(self.section_path.encode())
        h.update(b"\x00")
        h.update(self.text.encode())
        return h.hexdigest()


@dataclass(slots=True)
class Buffer:
    doc_id: str
    section_path: str
    text: str
    span_hashes: list[str] = field(default_factory=list)

    @property
    def hash(self) -> str:
        """Identifies this exact piece of this document."""
        return Span(self.doc_id, self.section_path, self.text).hash

    @property
    def approx_tokens(self) -> int:
        if not self.text:
            return 0
        return max(1, len(self.text) // _TOKEN_APPROX)


_SUPPORTED_EXTS = {".md", ".markdown", ".txt", ".pdf"}


def walk_folder(
    root: Path | str, *, on_error: Callable[[str, Exception], None] | None = None
) -> Iterator[Span]:
    """Recurse `root`, yielding Spans for every supported file type.

    Unsupported extensions are silently skipped. Files are sorted for
    deterministic ordering so the ingest ledger's span hashes are stable
    across runs. A file that cannot be parsed is reported to `on_error` and skipped;
    without `on_error` the exception is raised.
    """
    root_path = Path(root)
    for p in sorted(root_path.rglob("*")):
        # Skip symlinks: is_file() follows them, so a link named "x.md" pointing at any
        # readable file would otherwise be read and sent to the extraction LLM.
        if p.is_symlink() or not p.is_file() or p.suffix.lower() not in _SUPPORTED_EXTS:
            continue
        rel = p.relative_to(root_path).as_posix()
        suffix = p.suffix.lower()
        try:
            data = _read_regular_file(root_path, rel)
        except OSError:
            # Raced into a symlink / non-regular file, or vanished: skip it.
            continue
        if suffix in {".md", ".markdown"}:
            yield from _parse_markdown(data.decode(errors="replace"), rel)
        elif suffix == ".txt":
            text = data.decode(errors="replace").strip()
            if text:
                yield Span(doc_id=rel, section_path="", text=text)
        elif suffix == ".pdf":
            try:
                pages = list(_parse_pdf(data, rel))
            except Exception as e:  # pypdf raises many types on damaged files
                if on_error is None:
                    raise
                on_error(rel, e)
                continue
            yield from pages


def _read_regular_file(root: Path, rel: str) -> bytes:
    """Read `rel` under `root` without following any symlink on the way.

    The is_symlink() check in walk_folder is only advisory: the entry can be swapped
    for a symlink before it is opened. Opening each component with O_NOFOLLOW relative
    to the parent directory fd makes the open itself the check.
    """
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    parts = rel.split("/")
    fd = os.open(root, flags | getattr(os, "O_DIRECTORY", 0))
    try:
        for part in parts[:-1]:
            nxt = os.open(part, flags | getattr(os, "O_DIRECTORY", 0), dir_fd=fd)
            os.close(fd)
            fd = nxt
        nxt = os.open(parts[-1], flags | getattr(os, "O_NONBLOCK", 0), dir_fd=fd)
    finally:
        os.close(fd)
    with os.fdopen(nxt, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise OSError(f"not a regular file: {rel}")
        return f.read()


def _parse_markdown(text: str, rel: str) -> Iterator[Span]:
    md = MarkdownIt()
    tokens = md.parse(text)
    section_stack: list[str] = []
    buf: list[str] = []

    def emit() -> Span | None:
        if not buf:
            return None
        text = "\n\n".join(buf).strip()
        buf.clear()
        if not text:
            return None
        section = " / ".join(section_stack)[:_MAX_SECTION_PATH]
        return Span(doc_id=rel, section_path=section, text=text)

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.type == "heading_open":
            span = emit()
            if span:
                yield span
            inline = tokens[i + 1]
            level = int(tok.tag[1]) if tok.tag.startswith("h") else 1
            section_stack[level - 1 :] = [inline.content]
            i += 3
            continue
        if tok.type in ("inline", "fence", "code_block"):
            # `fence` is a triple-backtick block; `code_block` is the indented form.
            # Both carry their body in `tok.content` — capture so SQL/PL/SQL samples
            # in Oracle docs aren't silently dropped.
            buf.append(tok.content)
        i += 1

    span = emit()
    if span:
        yield span


def _parse_pdf(data: bytes, rel: str) -> Iterator[Span]:
    reader = PdfReader(io.BytesIO(data))
    for n, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            yield Span(doc_id=rel, section_path=f"page-{n + 1}", text=text)


def buffer_spans(
    spans: Iterable[Span],
    *,
    max_tokens: int,
    overlap_tokens: int,
) -> Iterator[Buffer]:
    """Group spans into token-bounded buffers, with overlap only at section boundaries.

    Buffer constraints:
    - All spans in a buffer come from the same (doc_id, section_path).
    - Buffer text size is approximately max_tokens (using char/4 heuristic).
    - When a buffer fills, the next buffer in the same section carries
      `overlap_tokens` worth of trailing text from the previous buffer.
    - When the section changes, the in-flight buffer is flushed with NO
      overlap into the new section.
    """
    cur_doc: str | None = None
    cur_section: str | None = None
    cur_text: list[str] = []
    cur_hashes: list[str] = []
    cur_tokens = 0

    def make_buffer() -> Buffer | None:
        if not cur_text:
            return None
        return Buffer(
            doc_id=cur_doc or "",
            section_path=cur_section or "",
            text="\n\n".join(cur_text).strip(),
            span_hashes=list(cur_hashes),
        )

    for span in spans:
        section_changed = (span.section_path != cur_section) or (span.doc_id != cur_doc)

        if section_changed:
            # Flush the in-flight buffer WITHOUT overlap into the new section.
            b = make_buffer()
            if b is not None:
                yield b
            cur_text = []
            cur_hashes = []
            cur_tokens = 0
            cur_doc = span.doc_id
            cur_section = span.section_path

        span_tokens = max(1, len(span.text) // _TOKEN_APPROX)

        # If adding this span would exceed the budget, flush WITH overlap.
        if cur_tokens + span_tokens > max_tokens and cur_text:
            b = make_buffer()
            if b is not None:
                yield b
            if overlap_tokens > 0:
                tail_chars = overlap_tokens * _TOKEN_APPROX
                joined = "\n\n".join(cur_text)
                tail = joined[-tail_chars:] if len(joined) > tail_chars else joined
                cur_text = [tail]
                cur_tokens = max(1, len(tail) // _TOKEN_APPROX)
                # Keep the trailing span's hash so the next buffer's span_hashes
                # acknowledges the overlap content. Without this, the pipeline's
                # ledger logic would misjudge "all spans already ledgered" because the
                # carried-over span's hash would be dropped from the buffer.
                cur_hashes = cur_hashes[-1:]
            else:
                cur_text = []
                cur_tokens = 0
                cur_hashes = []

        cur_text.append(span.text)
        cur_hashes.append(span.hash)
        cur_tokens += span_tokens

    b = make_buffer()
    if b is not None:
        yield b
