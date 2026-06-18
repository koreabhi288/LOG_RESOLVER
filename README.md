# RAG Error Support Assistant

A Retrieval-Augmented Generation (RAG) chatbot that answers Autodesk installation error questions using a local knowledge base and [Ollama](https://ollama.com/).

Ask about errors like **1603**, **1618**, or **1619** — the app semantically searches support articles in `data/`, then uses a local LLM to return causes and solutions.

## Features

- Semantic search over a local knowledge base (`data/` folder)
- Local LLM chat via Ollama (`qwen3:1.7b`)
- Local embeddings via Ollama (`nomic-embed-text`)
- Persistent vector store with [ChromaDB](https://www.trychroma.com/)
- Streamlit web UI and terminal CLI
- Source references with article titles and links

## How it works

```
User question
    → Embed query (Ollama)
    → Semantic search (ChromaDB)
    → Retrieve top matching chunks
    → Generate answer (Ollama qwen3:1.7b)
    → Response: summary, causes, solutions, sources
```

## Project structure

```
RAG_APP/
├── data/              # Knowledge base (text articles)
├── chroma_db/         # Vector index (generated)
├── config.py          # Model and RAG settings
├── loader.py          # Load and chunk articles
├── vectorstore.py     # ChromaDB + Ollama embeddings
├── rag.py             # RAG pipeline
├── build_index.py     # Build / rebuild vector index
├── app.py             # Streamlit web chatbot
├── chat_cli.py        # Terminal chatbot
└── requirements.txt
```

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/download) installed and running
- ~2 GB disk space for models

## Installation

```bash
git clone <your-repo-url>
cd RAG_POC/RAG_APP

python -m venv myenv

# Windows
myenv\Scripts\activate

# macOS / Linux
source myenv/bin/activate

pip install -r requirements.txt
```

## Pull Ollama models

```bash
ollama pull qwen3:1.7b
ollama pull nomic-embed-text
```

Make sure Ollama is running:

```bash
ollama serve
```

## Build the knowledge base index

Run this once before first use, and again after adding new files to `data/`:

```bash
python build_index.py
```

Expected output:

```text
Indexed N chunks from knowledge base into error_kb.
```

## Run the app

### Web UI (recommended)

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

Use **Rebuild knowledge base index** in the sidebar if you add new articles.

### Terminal chat

```bash
python chat_cli.py
```

Type `exit` or `quit` to leave.

## Example questions

- What causes install error 1603?
- How do I fix error 1619?
- AutoCAD 2025 install error 1618
- Fatal error during installation for Autodesk products

## Knowledge base format

Place `.txt` files in `data/` named `article_*.txt`. Each file should follow this structure:

```text
TITLE: Install error 1603: Fatal error during installation
SOURCE: https://example.com/support/article

Article body content here...
```

## Configuration

Edit `RAG_APP/config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `OLLAMA_MODEL` | `qwen3:1.7b` | Chat / generation model |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model for search |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama API URL |
| `CHUNK_SIZE` | `800` | Characters per text chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between chunks |
| `TOP_K` | `4` | Number of chunks retrieved per query |
| `EMBED_BATCH_SIZE` | `8` | Chunks embedded per batch during indexing |

## Troubleshooting

### Indexing fails with Ollama connection error

1. Confirm Ollama is running: `ollama list`
2. Pull both models: `ollama pull qwen3:1.7b` and `ollama pull nomic-embed-text`
3. Rebuild the index: `python build_index.py`

### `ConnectionResetError` on Windows in Streamlit

This is a harmless Windows asyncio warning when the browser refreshes. The app still runs if you see the local URL printed.

### Knowledge base shows 0 indexed chunks

Click **Rebuild knowledge base index** in the Streamlit sidebar, or run:

```bash
python build_index.py
```

### Answers are generic or missing context

- Add more relevant articles to `data/`
- Rebuild the index after adding files
- Increase `TOP_K` in `config.py`

## Tech stack

- [Python](https://www.python.org/)
- [Ollama](https://ollama.com/) — local LLM and embeddings
- [ChromaDB](https://www.trychroma.com/) — vector database
- [Streamlit](https://streamlit.io/) — web UI

## License

Add your license here.
