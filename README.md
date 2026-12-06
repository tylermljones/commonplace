# Commonplace

Search your own ebooks from Claude, by meaning and by exact words, with every answer pointing back to the book and chapter it came from.

Commonplace is a small local [MCP](https://modelcontextprotocol.io) server. You point it at a folder of EPUBs, it builds a search index on your machine, and Claude Desktop (or any MCP client) gets three tools for searching and reading those books. After the first run it needs no internet and sends your books nowhere.

The full write-up, with the reasoning behind each decision, is at [jnsy.studio/work/commonplace](https://www.jnsy.studio/work/commonplace).

## Who made it

Tyler Jones designed and specced Commonplace: what it should do, how search should behave, and the trade-offs below. Claude (Anthropic's model, through Claude Code) wrote the code.

## How search works

A question like "how do I handle a lowball offer" and a lookup like "Cialdini reciprocity" need different kinds of search, so Commonplace runs two and merges them.

- Semantic search. Each passage is embedded with [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5), running locally through `sentence-transformers`, and stored in ChromaDB (cosine distance). This finds passages that mean the same thing in different words.
- Keyword search. A BM25 index (`rank-bm25`) over the same passages catches exact names, terms and rare words that embeddings tend to blur.
- Merging. The two ranked lists are combined with Reciprocal Rank Fusion (k = 60): each passage scores `1 / (60 + rank)` in every list it appears in, and the scores are added. A passage both searches rate highly comes out on top, and there are no weights to tune between two incompatible score scales. Each result says whether it was matched by `semantic`, `keyword` or both.
- Exact phrases. Words in "double quotes" are a hard filter on both lists: every result must contain that phrase.

### Chunking

Books are split by chapter, then into passages of 480 tokens with 100 tokens of overlap, cutting at section headings and paragraph breaks where possible. The number comes from the model: bge-small reads at most 512 tokens and silently ignores the rest, so a bigger chunk would only be searched on its first 512 tokens. The overlap keeps an idea that straddles a cut findable from both sides.

Each passage is embedded with a short header (`book title | chapter | section`) so it carries some context, and queries get the prefix bge models expect for retrieval. Front matter such as copyright pages, contents and "also by" lists is skipped.

### Updating

Indexing is incremental. Each book file's SHA-256 hash is stored in `index_state.json`, so a re-run embeds only new or changed books and drops removed ones. You can stop it with Ctrl+C and the next run carries on. The running server notices when the keyword index changes and reloads it; restarting your MCP client is the surest way to have semantic search see new books too.

## The three tools

- `search_books(query, top_k=8, book="")`: hybrid search. Returns the best passages with book, author, chapter, section and `file_name`. `book` limits the search to titles, authors or file names containing that text.
- `read_book_section(file_name, chapter_or_keyword="", part=0)`: reads a whole chapter from the original text, chosen by number, title, section heading or any word in it. Leave `chapter_or_keyword` empty to get the chapter list. Long chapters come in parts of about 6,000 tokens.
- `list_books(filter_text="")`: lists indexed books and their exact file names, and says if any book files are waiting to be indexed.

## Run it on your own books

You need Python 3.10 or newer (built and used on 3.12) and some EPUBs without DRM.

### 1. Install

Windows (PowerShell):

    git clone https://github.com/tylermljones/commonplace.git
    cd commonplace
    py -3.12 -m venv venv
    .\venv\Scripts\python.exe -m pip install -r requirements.txt

macOS or Linux:

    git clone https://github.com/tylermljones/commonplace.git
    cd commonplace
    python3 -m venv venv
    ./venv/bin/python -m pip install -r requirements.txt

The commands below use the Windows path to Python; on macOS or Linux use `./venv/bin/python` instead.

### 2. Get a book to try

Any EPUB works. For a free, public-domain one, download Marcus Aurelius' *Meditations* as an EPUB from [Project Gutenberg](https://www.gutenberg.org/ebooks/2680) and save it in a new folder called `epubs`.

### 3. Convert and index

    .\venv\Scripts\python.exe epub_to_md.py epubs
    .\venv\Scripts\python.exe index.py

`epub_to_md.py` turns each EPUB into one Markdown file in `books/`, with a `## [n] Chapter` heading for each section of the book. `index.py` reads those files and builds the index next to the code: `chroma_db/`, `bm25_index.pkl` and `index_state.json`. The first run also downloads the embedding model (about 130 MB) into `models/`. Expect a minute or two per book on a laptop CPU.

Run both again whenever you add books. `index.py --rebuild` starts from scratch, which you need after changing the model or chunk settings in `common.py`. On Windows, double-clicking `update_library.bat` runs the indexer in its own window.

### 4. Connect Claude Desktop

In Claude Desktop, open Settings > Developer > Edit Config and add the server, using the full paths to your copy:

    {
      "mcpServers": {
        "commonplace": {
          "command": "C:\\path\\to\\commonplace\\venv\\Scripts\\python.exe",
          "args": ["C:\\path\\to\\commonplace\\server.py"],
          "env": { "PYTHONIOENCODING": "utf-8" }
        }
      }
    }

Fully quit Claude Desktop and reopen it. Then ask it something your books would know.

## Settings

- `RAG_BOOKS_DIR` (environment variable): the folder of book `.md` files to index and read. Defaults to `books/` inside this folder. If you change it, set it both where you run `index.py` and in the `env` block of the Claude Desktop config, so the indexer and the server read the same folder.
- `common.py`: the model, chunk size and overlap, and which chapter titles are skipped as boilerplate.

You can skip `epub_to_md.py` and make the Markdown files any other way. `index.py` expects one file per book, named `<number> - <Title> - <Author>.md`, with a `# Title` line, an optional `- Author: ...` line, and chapters as `## [1] Chapter title`. A file with no chapter headings is indexed as one long chapter.

## What's not in this repo

No books and no index. The index files hold text copied out of the books, so `.gitignore` keeps them, the `books/` folder, EPUBs and the downloaded model out of Git.

## Licence

MIT. See [LICENSE](LICENSE). It covers the code only, not any books you index with it.
