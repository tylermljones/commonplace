"""MCP server that lets Claude Desktop search and read the ebook library.

Tools:
  search_books      hybrid search: semantic (ChromaDB) + exact keywords (BM25), merged with RRF
  read_book_section read a whole chapter from the original .md file
  list_books        list indexed books

Important: this talks to Claude Desktop over stdin/stdout, so nothing here may
print() to stdout. Log messages go to stderr instead.
"""
from __future__ import annotations

import json
import logging
import os
import pickle
import re
import sys
import threading
from pathlib import Path

import common as C

logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="[books] %(message)s")
log = logging.getLogger("books")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

try:  # mcp SDK 1.x
    from mcp.server.fastmcp import FastMCP  # noqa: E402
except ImportError:  # mcp SDK 2.x renamed FastMCP to MCPServer (same API)
    from mcp.server.mcpserver import MCPServer as FastMCP  # noqa: E402

mcp = FastMCP("book-library")

RRF_K = 60            # standard Reciprocal Rank Fusion constant
PAGE_CHARS = 24_000   # ~6k tokens per page when reading a chapter


# ---------------------------------------------------------------------------
# Lazy-loaded resources (loaded in the background at startup, reloaded if the
# index is rebuilt while the server is running)
# ---------------------------------------------------------------------------
class Library:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.model = None
        self.collection = None
        self.bundle = None
        self.bundle_mtime = 0.0
        self.id_to_idx: dict[str, int] = {}
        self.book_to_idx: dict[str, list[int]] = {}

    def ensure(self) -> None:
        with self._lock:
            if self.model is None:
                log.info("Loading embedding model...")
                self.model = C.load_model(offline=True)
            if self.collection is None:
                import chromadb
                from chromadb.config import Settings

                client = chromadb.PersistentClient(
                    path=str(C.CHROMA_DIR), settings=Settings(anonymized_telemetry=False)
                )
                self.collection = client.get_collection(C.COLLECTION_NAME)
            mtime = C.BM25_PATH.stat().st_mtime if C.BM25_PATH.exists() else 0
            if self.bundle is None or mtime != self.bundle_mtime:
                if not mtime:
                    raise RuntimeError("No keyword index found. Run update_library.bat first.")
                log.info("Loading keyword index...")
                with open(C.BM25_PATH, "rb") as f:
                    self.bundle = pickle.load(f)
                self.bundle_mtime = mtime
                self.id_to_idx = {cid: i for i, cid in enumerate(self.bundle["ids"])}
                self.book_to_idx = {}
                for i, m in enumerate(self.bundle["metadatas"]):
                    self.book_to_idx.setdefault(m["file_name"], []).append(i)
                log.info(f"Ready: {len(self.bundle['ids']):,} chunks from {len(self.book_to_idx)} books.")


LIB = Library()


def _warm_up() -> None:
    try:
        LIB.ensure()
    except Exception as e:  # reported properly on first tool call
        log.warning(f"Warm-up failed: {e}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_state_books() -> dict:
    if not C.STATE_PATH.exists():
        return {}
    return json.loads(C.STATE_PATH.read_text(encoding="utf-8")).get("books", {})


def match_books(text: str) -> list[str]:
    """File names whose title, author or file name contain `text` (case-insensitive)."""
    books = load_state_books()
    t = text.strip().lower()
    if not t:
        return list(books)
    exact = [fn for fn, b in books.items() if t in (fn.lower(), b["title"].lower())]
    if exact:
        return exact
    return [
        fn for fn, b in books.items()
        if t in fn.lower() or t in b["title"].lower() or t in b.get("author", "").lower()
    ]


def resolve_file(file_name: str) -> tuple[Path | None, str]:
    """Find a book file from an exact name, partial name or title. Returns (path, error)."""
    files = {p.name: p for p in C.BOOKS_DIR.glob("*.md")}
    if file_name in files:
        return files[file_name], ""
    q = file_name.strip().lower().removesuffix(".md")
    hits = [n for n in files if q in n.lower()]
    if not hits:
        hits = [fn for fn in match_books(file_name) if fn in files]
    if len(hits) == 1:
        return files[hits[0]], ""
    if not hits:
        return None, f"No book matches '{file_name}'. Use list_books to see file names."
    return None, "Several books match; please use one exact file_name:\n" + "\n".join(f"- {h}" for h in hits[:20])


def fmt_hit(rank: int, doc: str, meta: dict, how: str) -> str:
    where = meta.get("chapter", "")
    if meta.get("section") and meta["section"].lower() not in where.lower():
        where += f" > {meta['section']}"
    return (
        f"[{rank}] {meta['book_title']}" + (f" ({meta['author']})" if meta.get("author") else "") + "\n"
        f"    chapter: [{meta.get('chapter_num', '?')}] {where}\n"
        f"    file_name: {meta['file_name']} | chunk {meta.get('chunk_index')} | matched by: {how}\n\n"
        f"{doc}\n"
    )


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@mcp.tool()
def search_books(query: str, top_k: int = 8, book: str = "") -> str:
    """Search the user's ebook library by meaning AND exact keywords.

    Combines semantic vector search with BM25 keyword search using Reciprocal Rank Fusion,
    and returns the best passages with book title, author, chapter and file_name.

    Args:
        query: What to look for. Natural language works ("how to handle a lowball offer").
            Put words in "double quotes" to require that exact phrase in every result.
        top_k: Number of passages to return (1-25, default 8).
        book: Optional. Limit the search to books whose title, author or file name
            contains this text (e.g. "Cialdini" or "Working Backwards").

    Tip: follow up with read_book_section(file_name, chapter) to read the whole chapter.
    """
    import numpy as np

    try:
        LIB.ensure()
    except Exception as e:
        return f"The library index isn't ready: {e}"
    top_k = max(1, min(int(top_k), 25))
    n_cand = max(50, top_k * 6)
    bundle = LIB.bundle
    docs, metas = bundle["documents"], bundle["metadatas"]

    # Optional book filter
    allowed_files = None
    if book.strip():
        allowed_files = match_books(book)
        if not allowed_files:
            return f"No indexed book matches '{book}'. Use list_books to check titles."

    # Exact phrases in "quotes"
    phrases = [p.lower() for p in re.findall(r'"([^"]+)"', query) if p.strip()]
    plain_query = query.replace('"', " ").strip()

    def phrase_ok(text: str) -> bool:
        low = text.lower()
        return all(p in low for p in phrases)

    # --- Semantic search (ChromaDB) ---
    q_vec = LIB.model.encode(
        C.QUERY_PREFIX + plain_query, normalize_embeddings=True, show_progress_bar=False
    ).tolist()
    where = {"file_name": {"$in": allowed_files}} if allowed_files else None
    n_vec = min(n_cand * (4 if phrases else 1), max(1, LIB.collection.count()))
    res = LIB.collection.query(
        query_embeddings=[q_vec], n_results=n_vec, where=where,
        include=["documents", "metadatas"],
    )
    found: dict[str, tuple[str, dict]] = {}
    vec_rank: list[str] = []
    for cid, d, m in zip(res["ids"][0], res["documents"][0], res["metadatas"][0]):
        if phrases and not phrase_ok(d):
            continue
        found[cid] = (d, m)
        vec_rank.append(cid)
    vec_rank = vec_rank[:n_cand]

    # --- Keyword search (BM25) ---
    kw_rank: list[str] = []
    tokens = C.bm25_tokens(plain_query)
    if tokens:
        scores = np.asarray(bundle["bm25"].get_scores(tokens))
        if allowed_files:
            mask = np.zeros(len(scores), dtype=bool)
            for fn in allowed_files:
                mask[LIB.book_to_idx.get(fn, [])] = True
            scores = np.where(mask, scores, 0.0)
        if phrases:
            candidates = np.flatnonzero(scores > 0)
            keep = [i for i in candidates if phrase_ok(docs[i])]
            scores = np.where(np.isin(np.arange(len(scores)), keep), scores, 0.0)
        k = min(n_cand, int((scores > 0).sum()))
        if k:
            top = np.argpartition(-scores, k - 1)[:k]
            top = top[np.argsort(-scores[top])]
            for i in top:
                cid = bundle["ids"][i]
                kw_rank.append(cid)
                found.setdefault(cid, (docs[i], metas[i]))

    # --- Reciprocal Rank Fusion ---
    fused: dict[str, float] = {}
    source: dict[str, set] = {}
    for name, ranking in (("semantic", vec_rank), ("keyword", kw_rank)):
        for r, cid in enumerate(ranking):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + r + 1)
            source.setdefault(cid, set()).add(name)
    best = sorted(fused, key=fused.get, reverse=True)[:top_k]

    if not best:
        hint = " with that exact phrase" if phrases else ""
        return f"No passages found{hint} for: {query}"

    out = [f"Top {len(best)} passages for: {query}" + (f"  (books matching '{book}')" if book else "") + "\n"]
    for r, cid in enumerate(best, 1):
        d, m = found[cid]
        out.append(fmt_hit(r, d, m, " + ".join(sorted(source[cid]))))
    return "\n".join(out)


@mcp.tool()
def read_book_section(file_name: str, chapter_or_keyword: str = "", part: int = 0) -> str:
    """Read a full chapter of a book from the original Markdown file.

    Args:
        file_name: The book's file_name from search results or list_books
            (a unique part of the title also works).
        chapter_or_keyword: Which chapter to open. Can be:
            - a chapter number as shown in search results, e.g. "7"
            - (part of) a chapter or section title, e.g. "The Golden Question"
            - any word or phrase; opens the chapter where it first appears
            - empty, to get the book's table of contents
        part: Long chapters are split into parts of ~6k tokens. 0 = automatic
            (the part containing your match); 1, 2, 3... to page through.
    """
    path, err = resolve_file(file_name)
    if not path:
        return err
    book = C.parse_book(path)
    q = chapter_or_keyword.strip()

    if not q:
        lines = [f"{book.title} ({book.author}) | file_name: {book.file_name}", "Chapters:"]
        for ch in book.chapters:
            lines.append(f"  [{ch.num}] {ch.title}  (~{len(ch.text.split()):,} words)")
        return "\n".join(lines)

    chapter, hit_at, note = None, 0, ""
    ql = q.lower()
    num = re.fullmatch(r"\[?(\d+)\]?", q)
    if num:
        chapter = next((c for c in book.chapters if c.num == int(num.group(1))), None)
    if chapter is None:
        for test in (lambda t: t.lower() == ql, lambda t: t.lower().startswith(ql), lambda t: ql in t.lower()):
            chapter = next((c for c in book.chapters if test(c.title)), None)
            if chapter:
                break
    if chapter is None:  # ### section headings
        for c in book.chapters:
            sec = next(((off, h) for off, h in c.sections if ql in h.lower()), None)
            if sec:
                chapter, hit_at = c, sec[0]
                break
    if chapter is None:  # plain keyword in the text
        counts = []
        for c in book.chapters:
            n = c.text.lower().count(ql)
            if n:
                counts.append((c, n))
        if counts:
            chapter = counts[0][0]
            hit_at = chapter.text.lower().find(ql)
            if len(counts) > 1:
                note = "'" + q + "' also appears in: " + ", ".join(
                    f"[{c.num}] {c.title} ({n}x)" for c, n in counts[1:12]
                )
    if chapter is None:
        return (
            f"Nothing in '{book.title}' matches '{q}'. "
            "Call again with an empty chapter_or_keyword to see the chapter list."
        )

    # Split long chapters into pages at paragraph breaks
    pages, buf, start, starts = [], "", 0, []
    for para in chapter.text.split("\n\n"):
        if buf and len(buf) + len(para) > PAGE_CHARS:
            pages.append(buf)
            starts.append(start)
            start += len(buf) + 2
            buf = para
        else:
            buf = f"{buf}\n\n{para}" if buf else para
    pages.append(buf)
    starts.append(start)

    if part and 1 <= part <= len(pages):
        idx = part - 1
    else:
        idx = max(i for i, s in enumerate(starts) if s <= hit_at)
    header = f"{book.title} ({book.author})\nChapter [{chapter.num}] {chapter.title}"
    if len(pages) > 1:
        header += f"  |  part {idx + 1} of {len(pages)}"
        if idx + 1 < len(pages):
            header += f" (use part={idx + 2} for the next part)"
    if note:
        header += "\n" + note
    return f"{header}\nfile_name: {book.file_name}\n\n{pages[idx]}"


@mcp.tool()
def list_books(filter_text: str = "") -> str:
    """List the books in the indexed library, with their exact file_name.

    Args:
        filter_text: Optional text to match against title, author or file name.
    """
    books = load_state_books()
    if not books:
        return "The library hasn't been indexed yet. Run update_library.bat."
    names = match_books(filter_text) if filter_text.strip() else list(books)
    rows = sorted(names, key=lambda fn: books[fn]["title"].lower())
    out = [f"{len(rows)} of {len(books)} indexed books" + (f" matching '{filter_text}'" if filter_text else "") + ":"]
    for fn in rows:
        b = books[fn]
        out.append(f"- {b['title']} | {b.get('author', '')} | file_name: {fn}")
    on_disk = {p.name for p in C.BOOKS_DIR.glob("*.md")}
    waiting = on_disk - set(books)
    if waiting and not filter_text:
        out.append(f"\n{len(waiting)} book file(s) are not indexed yet (run update_library.bat).")
    return "\n".join(out)


if __name__ == "__main__":
    threading.Thread(target=_warm_up, daemon=True).start()
    mcp.run()
