import re
from pathlib import Path

from config import DATA_DIR


def load_articles(data_dir: Path = DATA_DIR) -> list[dict]:
    articles = []
    for path in sorted(data_dir.glob("article_*.txt")):
        text = path.read_text(encoding="utf-8")
        title_match = re.search(r"TITLE:\s*(.+)", text)
        source_match = re.search(r"SOURCE:\s*(.+)", text)

        title = title_match.group(1).strip() if title_match else path.stem
        source = source_match.group(1).strip() if source_match else ""

        source_pos = text.find("SOURCE:")
        body = text
        if source_pos != -1:
            after_source = text[source_pos:].split("\n", 1)
            if len(after_source) > 1:
                body = after_source[1].strip()

        full_text = f"Title: {title}\nSource: {source}\n\n{body}"
        articles.append(
            {
                "id": path.stem,
                "text": full_text,
                "metadata": {
                    "title": title,
                    "source": source,
                    "file": path.name,
                },
            }
        )
    return articles


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks
