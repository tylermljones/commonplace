"""Incremental hybrid indexer for the ebook library.

Run:  python index.py            -> index new or changed books only
      python index.py --rebuild  -> wipe everything and index from scratch

What it does:
  1. Finds every .md file in BOOKS_DIR and compares its fingerprint (SHA-256 hash)
     with index_state.json, so only new or edited books get processed.
  2. Splits each book by chapter, then into ~480-token chunks with 100-token overlap,
     preferring to cut at ### section headings and paragraph breaks.
  3. Embeds the new chunks locally and stores them in ChromaDB (./chroma_db).
  4. Rebuilds the BM25 keyword index over every stored chunk (./bm25_index.pkl).

It is safe to stop with Ctrl+C: finished books are saved, and the next run carries on.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

import common as C

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def log(msg: str = "") -> None:
    tqdm.write(msg)


# ---------------------------------------------------------------------------
# State file
# ---------------------------------------------------------------------------
def load_state() -> dict:
    if C.STATE_PATH.exists():
        return json.loads(C.STATE_PATH.read_text(encoding="utf-8"))
    return {}


def save_state(state: dict) -> None:
    tmp = C.STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(C.STATE_PATH)


def settings_signature() -> dict:
    return {"model": C.MODEL_NAME, "chunk_tokens": C.CHUNK_TOKENS, "chunk_overlap": C.CHUNK_OVERLAP}


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def make_splitter(tokenizer):
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    def n_tokens(s: str) -> int:
        return len(tokenizer.encode(s, add_special_tokens=False))

    return RecursiveCharacterTextSplitter(
        chunk_size=C.CHUNK_TOKENS,
        chunk_overlap=C.CHUNK_OVERLAP,
        length_function=n_tokens,
        separators=["\n### ", "\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
        keep_separator="start",
        add_start_index=True,
    )


def chunk_book(path: Path, splitter) -> tuple[C.Book, list[dict]]:
    book = C.parse_book(path)
    chunks: list[dict] = []
    for ch in book.chapters:
        if C.SKIP_CHAPTER_RE.match(ch.title) or not ch.text.strip():
            continue
        for doc in splitter.create_documents([ch.text]):
            text = doc.page_content.strip()
            if len(text.split()) < 8:          # skip scraps like "### 1"
                continue
            section = C.section_at(ch, doc.metadata.get("start_index", 0))
            chunks.append(
                {
                    "text": text,
                    "meta": {
                        "book_title": book.title,
                        "author": book.author,
                        "file_name": book.file_name,
                        "chapter": ch.title,
                        "chapter_num": ch.num,
                        "section": section,
                    },
                }
            )
    for i, c in enumerate(chunks):
        c["meta"]["chunk_index"] = i
        c["id"] = hashlib.sha1(book.file_name.encode("utf-8")).hexdigest()[:16] + f"-{i:05d}"
    return book, chunks


def embed_input(c: dict) -> str:
    """Text actually fed to the embedding model: a little context, then the passage."""
    m = c["meta"]
    head = f"{m['book_title']} | {m['chapter']}"
    if m["section"] and m["section"].lower() not in m["chapter"].lower():
        head += f" | {m['section']}"
    return f"{head}\n{c['text']}"


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------
def rebuild_bm25(collection) -> int:
    from rank_bm25 import BM25Okapi

    total = collection.count()
    ids, docs, metas = [], [], []
    with tqdm(total=total, desc="Reading chunks", unit="chunk") as bar:
        for offset in range(0, total, 5000):
            got = collection.get(include=["documents", "metadatas"], limit=5000, offset=offset)
            ids += got["ids"]
            docs += got["documents"]
            metas += got["metadatas"]
            bar.update(len(got["ids"]))

    order = sorted(range(len(ids)), key=lambda i: (metas[i]["file_name"], metas[i]["chunk_index"]))
    ids = [ids[i] for i in order]
    docs = [docs[i] for i in order]
    metas = [metas[i] for i in order]

    corpus = [
        C.bm25_tokens(f"{m['book_title']} {m['chapter']} {m.get('section', '')} {d}")
        for d, m in tqdm(zip(docs, metas), total=len(docs), desc="Keyword index", unit="chunk")
    ]
    if not corpus:
        log("No chunks stored, so no keyword index was built.")
        return 0
    log("Building BM25 index...")
    bm25 = BM25Okapi(corpus)

    bundle = {
        "ids": ids,
        "documents": docs,
        "metadatas": metas,
        "bm25": bm25,
        "built_at": datetime.now().isoformat(timespec="seconds"),
        **settings_signature(),
    }
    tmp = C.BM25_PATH.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(C.BM25_PATH)
    return len(ids)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Index the ebook library for hybrid search.")
    ap.add_argument("--rebuild", action="store_true", help="delete the index and start from scratch")
    ap.add_argument("--books-dir", type=Path, default=C.BOOKS_DIR)
    args = ap.parse_args()
    started = time.time()

    books_dir: Path = args.books_dir
    if not books_dir.is_dir():
        sys.exit(f"Books folder not found: {books_dir}")

    if args.rebuild:
        log("Rebuild requested: deleting the old index.")
        shutil.rmtree(C.CHROMA_DIR, ignore_errors=True)
        for p in (C.BM25_PATH, C.STATE_PATH):
            p.unlink(missing_ok=True)

    state = load_state()
    if state and state.get("settings") != settings_signature():
        sys.exit(
            "The model or chunk settings in common.py changed since the last index.\n"
            "Run:  python index.py --rebuild"
        )
    state.setdefault("settings", settings_signature())
    state.setdefault("books", {})
    known: dict = state["books"]

    files = sorted(books_dir.glob("*.md"))
    log(f"Library: {books_dir}  ({len(files)} books found)")

    current = {}
    for p in tqdm(files, desc="Checking files", unit="book", leave=False):
        current[p.name] = C.file_hash(p)

    new = [n for n in current if n not in known]
    changed = [n for n in current if n in known and known[n]["hash"] != current[n]]
    removed = [n for n in known if n not in current]
    log(f"  new: {len(new)}   changed: {len(changed)}   removed: {len(removed)}   "
        f"unchanged: {len(current) - len(new) - len(changed)}")

    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(path=str(C.CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
    collection = client.get_or_create_collection(C.COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    for name in removed + changed:
        collection.delete(where={"file_name": name})
        known.pop(name, None)
    if removed or changed:
        save_state(state)

    todo = new + changed
    if not todo and not removed and C.BM25_PATH.exists():
        log("Everything is already up to date.")
        return

    if todo:
        log("Loading embedding model (the first run downloads about 130 MB)...")
        model = C.load_model()
        splitter = make_splitter(model.tokenizer)

        prepared = []
        for name in tqdm(todo, desc="Splitting books", unit="book"):
            book, chunks = chunk_book(books_dir / name, splitter)
            prepared.append((name, book, chunks))
        total_chunks = sum(len(c) for _, _, c in prepared)
        log(f"{total_chunks:,} chunks to embed from {len(prepared)} books.")

        try:
            with tqdm(total=total_chunks, desc="Embedding", unit="chunk") as bar:
                for name, book, chunks in prepared:
                    bar.set_postfix_str(book.title[:40])
                    collection.delete(where={"file_name": name})  # clears any half-finished earlier attempt
                    for start in range(0, len(chunks), 256):
                        batch = chunks[start:start + 256]
                        vectors = model.encode(
                            [embed_input(c) for c in batch],
                            batch_size=32,
                            normalize_embeddings=True,
                            show_progress_bar=False,
                        )
                        collection.add(
                            ids=[c["id"] for c in batch],
                            documents=[c["text"] for c in batch],
                            metadatas=[c["meta"] for c in batch],
                            embeddings=vectors.tolist(),
                        )
                        bar.update(len(batch))
                    known[name] = {
                        "hash": current[name],
                        "title": book.title,
                        "author": book.author,
                        "chapters": len(book.chapters),
                        "chunks": len(chunks),
                        "indexed_at": datetime.now().isoformat(timespec="seconds"),
                    }
                    save_state(state)
        except KeyboardInterrupt:
            log("\nStopped. Finished books are saved; run again to continue.")
            log("Rebuilding the keyword index for what's done so far...")
            rebuild_bm25(collection)
            sys.exit(1)

    n = rebuild_bm25(collection)
    mins = (time.time() - started) / 60
    log("")
    log(f"Done in {mins:.1f} min. {len(known)} books, {n:,} chunks indexed.")
    log(f"  Vector DB:     {C.CHROMA_DIR}")
    log(f"  Keyword index: {C.BM25_PATH}")
    log("Restart Claude Desktop (or just keep using it: the server picks up the new index automatically).")


if __name__ == "__main__":
    main()
