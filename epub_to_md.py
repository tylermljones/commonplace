"""Turn a folder of EPUB files into the Markdown files that index.py reads.

Run:  python epub_to_md.py <folder of .epub files> [--out books]

Each EPUB becomes one file, "<n> - <Title> - <Author>.md", laid out as:
    # Title
    - Author: ...
    ## Contents
    ## [1] Chapter title     <- one per section of the book, in reading order
    ### Heading              <- headings inside the chapter

Only new or changed EPUBs are converted on each run. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import posixpath
import re
import sys
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote
import xml.etree.ElementTree as ET

NS = {
    "c": "urn:oasis:names:tc:opendocument:xmlns:container",
    "opf": "http://www.idpf.org/2007/opf",
    "dc": "http://purl.org/dc/elements/1.1/",
    "ncx": "http://www.daisy.org/z3986/2005/ncx/",
    "xhtml": "http://www.w3.org/1999/xhtml",
    "epub": "http://www.idpf.org/2007/ops",
}
BLOCK = {"p", "div", "section", "article", "blockquote", "li", "tr", "br", "hr",
         "h1", "h2", "h3", "h4", "h5", "h6", "pre", "figcaption", "dd", "dt", "table", "ul", "ol"}
SKIP = {"script", "style", "head", "title", "svg"}


# ---------------------------------------------------------------------------
# HTML to text
# ---------------------------------------------------------------------------
class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in SKIP:
            self.skip += 1
        elif tag in BLOCK:
            self.out.append("\n\n")
            if re.fullmatch(r"h[1-6]", tag):
                self.out.append("### ")      # every heading becomes a section heading
            elif tag == "li":
                self.out.append("- ")
            elif tag == "blockquote":
                self.out.append("> ")

    def handle_startendtag(self, tag, attrs):
        if tag.lower() in ("br", "hr"):
            self.out.append("\n")

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag in BLOCK:
            self.out.append("\n\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(re.sub(r"\s+", " ", data))

    def text(self):
        t = "".join(self.out)
        t = re.sub(r"[ \t]+\n", "\n", t)
        t = re.sub(r"\n[ \t]+", "\n", t)
        t = re.sub(r"^(### |- |> )\s*$", "", t, flags=re.M)
        t = re.sub(r"\n{3,}", "\n\n", t)
        return t.strip()


def html_to_text(raw: str) -> str:
    p = TextExtractor()
    try:
        p.feed(raw)
        p.close()
    except Exception:
        pass  # badly formed HTML: keep whatever was read before the error
    return p.text()


# ---------------------------------------------------------------------------
# EPUB reading
# ---------------------------------------------------------------------------
def read_xml(z, name):
    return ET.fromstring(z.read(name))


def toc_titles(z, manifest, spine_toc_id):
    """Map content-file path -> first table-of-contents title pointing at it."""
    titles = {}

    def add(href, label, base):
        if not href or not label:
            return
        path = posixpath.normpath(posixpath.join(base, unquote(href.split("#")[0])))
        titles.setdefault(path, " ".join(label.split()))

    # EPUB3 nav
    for item in manifest.values():
        if "nav" in (item.get("properties") or "").split():
            try:
                navpath = item["path"]
                root = read_xml(z, navpath)
                base = posixpath.dirname(navpath)
                for nav in root.iter("{%s}nav" % NS["xhtml"]):
                    if nav.get("{%s}type" % NS["epub"]) not in (None, "toc"):
                        continue
                    for a in nav.iter("{%s}a" % NS["xhtml"]):
                        add(a.get("href"), "".join(a.itertext()), base)
            except Exception:
                pass
    # EPUB2 NCX
    ncx = manifest.get(spine_toc_id) if spine_toc_id else None
    if not ncx:
        ncx = next((m for m in manifest.values() if m.get("media") == "application/x-dtbncx+xml"), None)
    if ncx:
        try:
            root = read_xml(z, ncx["path"])
            base = posixpath.dirname(ncx["path"])
            for np in root.iter("{%s}navPoint" % NS["ncx"]):
                lab = np.find("ncx:navLabel/ncx:text", NS)
                con = np.find("ncx:content", NS)
                if lab is not None and con is not None:
                    add(con.get("src"), lab.text or "", base)
        except Exception:
            pass
    return titles


def extract_epub(path: Path) -> tuple[dict, list[tuple[str | None, str]]]:
    """Return (metadata, [(section title, section text), ...]) in reading order."""
    with zipfile.ZipFile(path) as z:
        cont = read_xml(z, "META-INF/container.xml")
        opf_path = cont.find(".//c:rootfile", NS).get("full-path")
        opf_dir = posixpath.dirname(opf_path)
        opf = read_xml(z, opf_path)

        md = opf.find("opf:metadata", NS)
        meta = {"title": None, "authors": []}
        if md is not None:
            meta["title"] = (md.findtext("dc:title", default="", namespaces=NS) or "").strip() or None
            meta["authors"] = [a.text.strip() for a in md.findall("dc:creator", NS) if a.text]

        manifest = {}
        for it in opf.find("opf:manifest", NS):
            href = it.get("href")
            if not href:
                continue
            manifest[it.get("id")] = {
                "path": posixpath.normpath(posixpath.join(opf_dir, unquote(href))),
                "media": it.get("media-type"),
                "properties": it.get("properties"),
            }
        spine = opf.find("opf:spine", NS)
        titles = toc_titles(z, manifest, spine.get("toc"))
        names = set(z.namelist())
        sections = []
        for ref in spine.findall("opf:itemref", NS):
            item = manifest.get(ref.get("idref"))
            if not item or item["path"] not in names:
                continue
            if "html" not in (item["media"] or "") and not item["path"].lower().endswith((".html", ".htm", ".xhtml")):
                continue
            text = html_to_text(z.read(item["path"]).decode("utf-8", errors="replace"))
            if len(text) < 40:
                continue
            sections.append((section_title(text, titles.get(item["path"]), sections), text))
        return meta, sections


def section_title(text: str, toc_title: str | None, earlier: list) -> str | None:
    # Prefer a heading at the very start of the section (tables of contents are sometimes
    # misaligned), then the table-of-contents label, then any heading in the section.
    m = re.match(r"(?:### (.{2,120})\n\n?){1,2}", text)
    heads = re.findall(r"^### (.{2,120})$", text[:400], flags=re.M) if m else []
    if heads:
        return ": ".join(h.strip() for h in heads[:2])
    if toc_title:
        return toc_title
    m = re.search(r"^### (.{3,120})$", text, flags=re.M)
    if m:
        return m.group(1).strip()
    # Badly marked-up books: use short opening lines like "2" / "Science and Hope"
    lead = []
    for ln in [l.strip("#>- ").strip() for l in text.split("\n") if l.strip()][:3]:
        if len(ln) <= 70 and not re.search(r"[.,;:!?\"”]$", ln):
            lead.append(ln)
        else:
            break
    if lead and len(" ".join(lead)) <= 90:
        return " ".join(lead)
    if earlier and earlier[-1][0]:
        return "(cont.) " + earlier[-1][0].replace("(cont.) ", "")
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def safe(s: str, n: int = 80) -> str:
    s = re.sub(r"[^\w\s.\-]", "", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()[:n].strip()


def to_markdown(title: str, authors: list[str], sections: list) -> str:
    lines = [f"# {title}", "", f"- Author: {', '.join(authors)}", ""]
    lines += ["## Contents", ""] + [f"{i + 1}. {t or '(untitled section)'}" for i, (t, _) in enumerate(sections)] + [""]
    for i, (t, text) in enumerate(sections):
        lines += [f"## [{i + 1}] {t or '(untitled section)'}", "", text, ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert a folder of EPUBs into Markdown for index.py.")
    ap.add_argument("epub_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "books")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    epubs = sorted(args.epub_dir.glob("*.epub"))
    if not epubs:
        sys.exit(f"No .epub files found in {args.epub_dir}")
    args.out.mkdir(parents=True, exist_ok=True)

    # Remembers each EPUB's number, size and date, so unchanged books are skipped next time.
    man_path = args.out / "converted.json"
    manifest = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
    next_num = max((v["num"] for v in manifest.values()), default=0) + 1

    done = failed = 0
    for epub in epubs:
        st = epub.stat()
        prev = manifest.get(epub.name)
        if prev and prev["size"] == st.st_size and prev["mtime"] == int(st.st_mtime) \
                and (args.out / prev["file"]).exists():
            continue
        try:
            meta, sections = extract_epub(epub)
        except Exception as e:
            print(f"  Failed: {epub.name}: {e}")
            failed += 1
            continue
        num = prev["num"] if prev else next_num
        next_num = max(next_num, num + 1)
        title = meta["title"] or epub.stem
        authors = meta["authors"] or ["Unknown"]
        fname = f"{num} - {safe(title, 70)} - {safe(', '.join(authors), 40)}.md"
        if prev and prev["file"] != fname:
            (args.out / prev["file"]).unlink(missing_ok=True)
        (args.out / fname).write_text(to_markdown(title, authors, sections), encoding="utf-8")
        manifest[epub.name] = {"num": num, "size": st.st_size, "mtime": int(st.st_mtime), "file": fname}
        man_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"  Converted: {title} ({len(sections)} sections)")
        done += 1

    print(f"{done} converted, {failed} failed, {len(epubs) - done - failed} unchanged. Output: {args.out}")


if __name__ == "__main__":
    main()
