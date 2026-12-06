"""Shared settings and helpers for index.py and server.py.

Everything that both scripts must agree on (paths, model, how a book is parsed,
how text is turned into keyword tokens) lives here so they never drift apart.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths and settings
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
# Folder of book .md files (epub_to_md.py makes them). Set RAG_BOOKS_DIR to keep them elsewhere.
BOOKS_DIR = Path(os.environ.get("RAG_BOOKS_DIR", PROJECT_DIR / "books"))
CHROMA_DIR = PROJECT_DIR / "chroma_db"
BM25_PATH = PROJECT_DIR / "bm25_index.pkl"
STATE_PATH = PROJECT_DIR / "index_state.json"
MODEL_DIR = PROJECT_DIR / "models"          # embedding model is cached here, so it works offline

COLLECTION_NAME = "books"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
# bge-small reads at most 512 tokens, so chunks are kept a little under that.
# (Anything past 512 tokens would be silently ignored by the semantic search.)
CHUNK_TOKENS = 480
CHUNK_OVERLAP = 100
# bge models work best when search queries (not passages) carry this prefix.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Chapters that are just publishing boilerplate and not worth indexing.
SKIP_CHAPTER_RE = re.compile(
    r"^(copyright|contents|table of contents|also by|other books by|praise for|"
    r"about the publisher|cover|title page|newsletter|sign up)\b",
    re.IGNORECASE,
)

CHAPTER_RE = re.compile(r"^## \[(\d+)\]\s*(.*)$")
SECTION_RE = re.compile(r"^### +(.*)$")
FILENAME_RE = re.compile(r"^\d+\s*-\s*(.+?)\s+-\s+(.+)\.md$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Book parsing
# ---------------------------------------------------------------------------
@dataclass
class Chapter:
    num: int
    title: str
    text: str                     # chapter body, including its ### headings
    sections: list[tuple[int, str]] = field(default_factory=list)  # (char offset, heading)


@dataclass
class Book:
    file_name: str
    title: str
    author: str
    chapters: list[Chapter]


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def title_from_filename(file_name: str) -> tuple[str, str]:
    """'102 - Working Backwards - Colin Bryar Bill Carr.md' -> ('Working Backwards', 'Colin Bryar Bill Carr')"""
    m = FILENAME_RE.match(file_name)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return Path(file_name).stem, ""


def parse_book(path: Path) -> Book:
    """Read one library .md file.

    The files look like:
        # Book Title
        - Author: ...
        ## Contents        <- table of contents, skipped
        ## [1] Chapter     <- real chapters
        ### Section
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    fn_title, fn_author = title_from_filename(path.name)
    title, author = fn_title, fn_author
    for line in lines[:15]:
        if line.startswith("# ") and title == fn_title:
            title = line[2:].strip() or fn_title
        elif line.lower().startswith("- author:"):
            author = line.split(":", 1)[1].strip() or fn_author

    chapters: list[Chapter] = []
    cur_num, cur_title, buf = None, "", []

    def flush():
        if cur_num is None:
            return
        body = "\n".join(buf).strip("\n")
        sections, offset = [], 0
        for ln in body.split("\n"):
            m = SECTION_RE.match(ln)
            if m:
                sections.append((offset, m.group(1).strip()))
            offset += len(ln) + 1
        chapters.append(Chapter(cur_num, cur_title, body, sections))

    for line in lines:
        m = CHAPTER_RE.match(line)
        if m:
            flush()
            cur_num, cur_title, buf = int(m.group(1)), m.group(2).strip(), []
        elif cur_num is not None:
            buf.append(line)
    flush()

    # A file with no "## [n]" chapters is treated as one big chapter.
    if not chapters:
        chapters = [Chapter(1, title, text, [])]
    return Book(path.name, title, author, chapters)


def section_at(chapter: Chapter, offset: int) -> str:
    """Name of the ### section that a character offset falls inside."""
    name = ""
    for off, heading in chapter.sections:
        if off <= offset:
            name = heading
        else:
            break
    return name


# ---------------------------------------------------------------------------
# Keyword tokens for BM25
# ---------------------------------------------------------------------------
_STOPWORDS = set(
    "a an and are as at be but by for from has have he her his i if in into is it its "
    "me my no not of on or our she so than that the their them then there these they "
    "this to was we were what when which who will with you your".split()
)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def bm25_tokens(text: str) -> list[str]:
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    return [t for t in _TOKEN_RE.findall(text) if t not in _STOPWORDS]


# ---------------------------------------------------------------------------
# Embedding model
# ---------------------------------------------------------------------------
def load_model(offline: bool = False):
    """Load the local embedding model. First run downloads it (~130 MB) into ./models."""
    if offline and MODEL_DIR.exists():
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()  # hides the harmless "sequence longer than 512" warning
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME, cache_folder=str(MODEL_DIR))
