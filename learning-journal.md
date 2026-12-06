# Learning journal

## 2026-12-06: Making Commonplace public-ready

What we built. A clean copy of the Commonplace code, ready to share on GitHub, so people reading the portfolio can see the engineering behind the project page. The working copy that searches the real library stays exactly where it was, untouched.

What changed in the code.
- The books folder was hard-coded to a path on this PC. It now defaults to a `books` folder next to the code, and the `RAG_BOOKS_DIR` setting (an environment variable: a named value a program reads when it starts) points it anywhere else.
- The search tool's description no longer mentions how many books are in the library.
- New `epub_to_md.py` turns a folder of EPUBs into the Markdown files the indexer reads. Before, that step lived in a separate script tied to Calibre's folder layout, so a stranger had no way in.
- A strict `.gitignore` keeps the index, the model, any books and any `.env` file out of Git. That matters because the index files hold text copied out of the books.

What went wrong. Nothing broke, but the risk was real: the original folder sits next to the book collection and holds book text in its index files. The fix was to start a fresh folder and copy in only the code, rather than clean up the old one.

How we tested it. Made a tiny invented EPUB (two short chapters, no real book text), converted it, indexed it twice (the second run correctly did nothing), then called all three tools through a real MCP client: meaning search, exact-phrase search, the book filter, the chapter list and reading a chapter. All of it ran in a throwaway folder, away from the real index.

New concept. Separating code from data: the code can be public while the data it works on stays private, as long as the data's location is a setting rather than written into the code.
