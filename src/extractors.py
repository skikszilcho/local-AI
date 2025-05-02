# src/extractors.py
"""
Text extraction dispatcher for the RAG ingestion pipeline.

Public API
----------
    extract_text(path: Path) -> str
        Extract plain text from any supported file type.
        Raises ExtractionError on failure.

Supported formats
-----------------
    .txt                — raw read
    .md                 — markdown-it-py token stripping
    .pdf                — pypdf page text
    .docx               — python-docx paragraphs + table cells
    .pptx               — python-pptx slide text frames + notes
    .xlsx               — openpyxl worksheet cell values
    .csv                — stdlib csv, all rows joined
    .html / .htm        — BeautifulSoup lxml get_text()
    .py .js .ts .go     — tree-sitter AST: functions, classes,
    .java .c .cpp .h      docstrings, comments; falls back to raw read
    .sh .bash           — tree-sitter Bash grammar; falls back to raw read
    .sql                — tree-sitter SQL grammar; falls back to raw read
    .yaml .yml .json    — raw read (config/data, no AST needed)
    .toml               — raw read
"""
from __future__ import annotations

import csv
import io
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class ExtractionError(Exception):
    """Raised when text extraction fails for a given file."""


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def extract_text(path: Path) -> str:
    """
    Dispatch to the correct extractor based on file extension.

    Parameters
    ----------
    path : Path
        Absolute or relative path to the file to extract.

    Returns
    -------
    str
        Extracted plain text.  May be empty if the file contains no
        text-extractable content (e.g. an image-only PDF).

    Raises
    ------
    ExtractionError
        If the file extension is unsupported or extraction fails.
    """
    ext = path.suffix.lower()
    extractor = _REGISTRY.get(ext)
    if extractor is None:
        raise ExtractionError(
            f"Unsupported file extension '{ext}' for file '{path}'. "
            f"Supported extensions: {sorted(_REGISTRY.keys())}"
        )
    try:
        text = extractor(path)
        logger.debug(
            "Extracted %d characters from '%s' (ext=%s).",
            len(text),
            path.name,
            ext,
        )
        return text
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError(
            f"Failed to extract text from '{path}': {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Per-format extractors
# ---------------------------------------------------------------------------

def _extract_txt(path: Path) -> str:
    """Read plain text files as UTF-8, falling back to latin-1."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")


def _extract_md(path: Path) -> str:
    """
    Parse Markdown with markdown-it-py and return plain text.

    Iterates the token stream produced by the parser, collecting the
    content of inline tokens (actual text nodes) and fenced code block
    content.  Block-level markup (headings, bullets, etc.) is discarded
    — only the human-readable words are kept.
    """
    from markdown_it import MarkdownIt

    md = MarkdownIt()
    tokens = md.parse(path.read_text(encoding="utf-8"))
    parts: list[str] = []

    for token in tokens:
        # Top-level tokens contain children (inline tokens).
        if token.children:
            for child in token.children:
                if child.type == "text" or child.type == "code_inline":
                    parts.append(child.content)
        # Fenced / indented code blocks sit at the top level.
        if token.type == "fence" or token.type == "code_block":
            parts.append(token.content)

    return "\n".join(parts)


def _extract_pdf(path: Path) -> str:
    """Extract text from every page of a PDF using pypdf."""
    import pypdf

    reader = pypdf.PdfReader(str(path))
    parts: list[str] = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        parts.append(page_text)
    return "\n".join(parts)


def _extract_docx(path: Path) -> str:
    """
    Extract paragraphs and table cell text from a .docx file.

    python-docx exposes paragraphs directly on the document and also
    within table cells.  Both are collected so tables are not silently
    dropped.
    """
    import docx  # python-docx

    doc = docx.Document(str(path))
    parts: list[str] = []

    # Body paragraphs
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text)

    # Table cells
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    parts.append(cell.text)

    return "\n".join(parts)


def _extract_pptx(path: Path) -> str:
    """
    Extract text frames and speaker notes from every slide of a .pptx.
    """
    from pptx import Presentation

    prs = Presentation(str(path))
    parts: list[str] = []

    for slide_num, slide in enumerate(prs.slides, start=1):
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    text = para.text.strip()
                    if text:
                        parts.append(text)
        # Speaker notes
        if slide.has_notes_slide:
            notes_text = slide.notes_slide.notes_text_frame.text.strip()
            if notes_text:
                parts.append(f"[Slide {slide_num} notes] {notes_text}")

    return "\n".join(parts)


def _extract_xlsx(path: Path) -> str:
    """
    Extract all cell values from every worksheet of an .xlsx file.

    Cells are joined with tabs within a row and newlines between rows.
    Empty rows are skipped.
    """
    import openpyxl

    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    parts: list[str] = []

    for sheet in wb.worksheets:
        parts.append(f"[Sheet: {sheet.title}]")
        for row in sheet.iter_rows(values_only=True):
            cells = [str(c) for c in row if c is not None]
            if cells:
                parts.append("\t".join(cells))

    wb.close()
    return "\n".join(parts)


def _extract_csv(path: Path) -> str:
    """Join all CSV rows into a newline-separated string."""
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = path.read_text(encoding="latin-1")

    reader = csv.reader(io.StringIO(text))
    rows = ["\t".join(row) for row in reader if any(cell.strip() for cell in row)]
    return "\n".join(rows)


def _extract_html(path: Path) -> str:
    """Strip HTML tags with BeautifulSoup and return plain text."""
    from bs4 import BeautifulSoup

    try:
        raw = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raw = path.read_text(encoding="latin-1")

    soup = BeautifulSoup(raw, "lxml")
    return soup.get_text(separator="\n")


# ---------------------------------------------------------------------------
# Tree-sitter helpers
# ---------------------------------------------------------------------------

# Map from file extension to (tree-sitter language module, language name).
# The module is imported lazily so a missing grammar only causes a fallback,
# not an import-time crash.
_TS_LANG_MAP: dict[str, tuple[str, str]] = {
    ".py":   ("tree_sitter_python",     "python"),
    ".js":   ("tree_sitter_javascript", "javascript"),
    ".ts":   ("tree_sitter_typescript", "typescript"),
    ".go":   ("tree_sitter_go",         "go"),
    ".java": ("tree_sitter_java",       "java"),
    ".c":    ("tree_sitter_c",          "c"),
    ".cpp":  ("tree_sitter_cpp",        "cpp"),
    ".h":    ("tree_sitter_c",          "c"),
    ".sh":   ("tree_sitter_bash",       "bash"),
    ".bash": ("tree_sitter_bash",       "bash"),
    ".sql":  ("tree_sitter_sql",        "sql"),
}


def _get_ts_language(module_name: str, lang_name: str) -> Optional[object]:
    """
    Import and return a tree-sitter Language object for the given grammar.
    Returns None if the grammar package is not installed.
    """
    try:
        import importlib
        import tree_sitter

        module = importlib.import_module(module_name)
        # tree-sitter >=0.22 exposes language() directly on the module.
        if hasattr(module, "language"):
            return tree_sitter.Language(module.language())
        # Older API: module.Language
        if hasattr(module, "Language"):
            return tree_sitter.Language(module.Language)
        logger.warning("Grammar module '%s' has no known language entry point.", module_name)
        return None
    except Exception as exc:
        logger.warning("Could not load tree-sitter grammar '%s': %s", module_name, exc)
        return None


def _extract_with_tree_sitter(path: Path, ext: str) -> str:
    """
    Parse source code with tree-sitter and extract structured text blocks.

    Extracts:
    - Function and class/method definition names and any leading docstrings
    - Line comments (// # -- etc.) and block comments
    - For SQL: statement types, table/object references, inline comments

    Falls back to raw file read if the grammar is unavailable or if
    parsing produces no useful nodes.
    """
    import tree_sitter

    module_name, lang_name = _TS_LANG_MAP[ext]
    language = _get_ts_language(module_name, lang_name)

    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ExtractionError(f"Cannot read '{path}': {exc}") from exc

    if language is None:
        logger.info(
            "tree-sitter grammar for '%s' unavailable — falling back to raw read for '%s'.",
            ext,
            path.name,
        )
        return _fallback_raw(raw)

    try:
        parser = tree_sitter.Parser(language)
        tree = parser.parse(raw)
    except Exception as exc:
        logger.warning(
            "tree-sitter parse failed for '%s': %s — falling back to raw read.",
            path.name,
            exc,
        )
        return _fallback_raw(raw)

    parts: list[str] = []
    _walk_tree(tree.root_node, raw, parts, lang_name)

    if parts:
        return "\n".join(parts)

    # Parse succeeded but yielded nothing useful — fall back to raw.
    logger.debug(
        "tree-sitter walk yielded no content for '%s' — falling back to raw read.",
        path.name,
    )
    return _fallback_raw(raw)


def _fallback_raw(raw: bytes) -> str:
    """Decode raw bytes to string with lenient error handling."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


# Node types that carry user-visible text we want to index.
_COMMENT_TYPES = frozenset({
    "comment", "line_comment", "block_comment",
    "multiline_comment", "doc_comment",
})

_DEF_TYPES = frozenset({
    # Generic
    "function_definition", "function_declaration",
    "method_definition", "method_declaration",
    "class_definition", "class_declaration",
    "constructor_declaration",
    # Go / Rust
    "func_literal", "source_file",
    # SQL
    "create_table_statement", "select_statement",
    "insert_statement", "update_statement", "delete_statement",
    "create_view_statement",
})

_STRING_TYPES = frozenset({
    "string", "string_literal", "interpreted_string_literal",
    "raw_string_literal", "string_content",
})


def _walk_tree(
    node: object,
    src: bytes,
    parts: list[str],
    lang: str,
    depth: int = 0,
    max_depth: int = 12,
) -> None:
    """
    Recursively walk the tree-sitter parse tree collecting useful text.

    We extract:
    - The name (identifier) child of function/class definitions.
    - The text of comment nodes.
    - The text of string literals that appear as the first statement
      inside a function/class body (docstrings in Python).
    """
    if depth > max_depth:
        return

    node_type: str = node.type  # type: ignore[attr-defined]
    children = node.children    # type: ignore[attr-defined]

    if node_type in _COMMENT_TYPES:
        text = src[node.start_byte:node.end_byte].decode("utf-8", errors="replace").strip()  # type: ignore[attr-defined]
        if text:
            parts.append(text)
        return  # No need to descend into comment nodes.

    if node_type in _DEF_TYPES:
        # Pull the identifier/name child.
        for child in children:
            if child.type in ("identifier", "name", "function_name", "class_name"):
                name = src[child.start_byte:child.end_byte].decode("utf-8", errors="replace")  # type: ignore[attr-defined]
                parts.append(f"{node_type}: {name}")
                break

    # Descend into children.
    for child in children:
        _walk_tree(child, src, parts, lang, depth + 1, max_depth)


def _extract_raw(path: Path) -> str:
    """Raw text read — used for YAML, JSON, TOML, etc."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")


def _make_ts_extractor(ext: str):
    """Return a closure that calls _extract_with_tree_sitter for a given ext."""
    def _extractor(path: Path) -> str:
        return _extract_with_tree_sitter(path, ext)
    return _extractor


# ---------------------------------------------------------------------------
# Extension → extractor registry
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, object] = {
    # Plain text
    ".txt":  _extract_txt,
    ".md":   _extract_md,
    # Documents
    ".pdf":  _extract_pdf,
    ".docx": _extract_docx,
    ".pptx": _extract_pptx,
    # Spreadsheets
    ".xlsx": _extract_xlsx,
    ".csv":  _extract_csv,
    # Web
    ".html": _extract_html,
    ".htm":  _extract_html,
    # Code — tree-sitter with fallback
    ".py":   _make_ts_extractor(".py"),
    ".js":   _make_ts_extractor(".js"),
    ".ts":   _make_ts_extractor(".ts"),
    ".go":   _make_ts_extractor(".go"),
    ".java": _make_ts_extractor(".java"),
    ".c":    _make_ts_extractor(".c"),
    ".cpp":  _make_ts_extractor(".cpp"),
    ".h":    _make_ts_extractor(".h"),
    ".sh":   _make_ts_extractor(".sh"),
    ".bash": _make_ts_extractor(".bash"),
    ".sql":  _make_ts_extractor(".sql"),
    # Config / data — raw read
    ".yaml": _extract_raw,
    ".yml":  _extract_raw,
    ".json": _extract_raw,
    ".toml": _extract_raw,
}
