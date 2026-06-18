import time

import chromadb
import ollama
from chromadb.utils.embedding_functions import OllamaEmbeddingFunction

from config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    EMBED_BATCH_SIZE,
    EMBED_MAX_RETRIES,
    EMBEDDING_MODEL,
    OLLAMA_HOST,
)
from loader import chunk_text, load_articles


def _warmup_embedding_model() -> None:
    client = ollama.Client(host=OLLAMA_HOST)
    client.embed(model=EMBEDDING_MODEL, input="warmup")


class VectorStore:
    def __init__(self) -> None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.embedding_fn = OllamaEmbeddingFunction(
            model_name=EMBEDDING_MODEL,
            url=OLLAMA_HOST,
        )
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn,
        )

    @property
    def document_count(self) -> int:
        return self.collection.count()

    def _add_batch_with_retry(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict],
    ) -> None:
        last_error: Exception | None = None
        for attempt in range(1, EMBED_MAX_RETRIES + 1):
            try:
                self.collection.add(ids=ids, documents=documents, metadatas=metadatas)
                return
            except Exception as exc:
                last_error = exc
                if attempt < EMBED_MAX_RETRIES:
                    _warmup_embedding_model()
                    time.sleep(attempt * 2)
        raise RuntimeError(
            f"Failed to embed batch after {EMBED_MAX_RETRIES} attempts: {last_error}"
        ) from last_error

    def build_index(self, reset: bool = True) -> int:
        _warmup_embedding_model()

        if reset and self.document_count > 0:
            self.client.delete_collection(COLLECTION_NAME)
            self.collection = self.client.get_or_create_collection(
                name=COLLECTION_NAME,
                embedding_function=self.embedding_fn,
            )

        articles = load_articles()
        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict] = []

        for article in articles:
            chunks = chunk_text(article["text"], CHUNK_SIZE, CHUNK_OVERLAP)
            for index, chunk in enumerate(chunks):
                chunk_id = f"{article['id']}_chunk_{index}"
                ids.append(chunk_id)
                documents.append(chunk)
                metadatas.append(article["metadata"])

        if not ids:
            return 0

        for start in range(0, len(ids), EMBED_BATCH_SIZE):
            end = start + EMBED_BATCH_SIZE
            self._add_batch_with_retry(
                ids=ids[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
            )

        return len(ids)

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        if self.document_count == 0:
            return []

        results = self.collection.query(query_texts=[query], n_results=top_k)
        hits: list[dict] = []

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for doc, meta, distance in zip(documents, metadatas, distances):
            hits.append(
                {
                    "text": doc,
                    "metadata": meta,
                    "score": 1 - distance,
                }
            )
        return hits
