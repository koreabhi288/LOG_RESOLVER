from dataclasses import dataclass

import ollama

from config import OLLAMA_HOST, OLLAMA_MODEL, TOP_K
from vectorstore import VectorStore

SYSTEM_PROMPT = """You are a technical support assistant for Autodesk installation errors.
Answer using ONLY the provided knowledge base context.
If the context does not contain enough information, say what is missing and suggest general troubleshooting steps.
Be concise and practical."""


@dataclass
class RAGResponse:
    answer: str
    sources: list[dict]
    contexts: list[str]


class RAGPipeline:
    def __init__(self, vector_store: VectorStore | None = None) -> None:
        self.vector_store = vector_store or VectorStore()
        self.client = ollama.Client(host=OLLAMA_HOST)

    def retrieve(self, question: str, top_k: int = TOP_K) -> list[dict]:
        return self.vector_store.search(question, top_k=top_k)

    def _build_prompt(self, question: str, hits: list[dict]) -> str:
        if not hits:
            return (
                f"{SYSTEM_PROMPT}\n\n"
                "Knowledge base context:\n"
                "No relevant documents were found.\n\n"
                f"User question: {question}\n\n"
                "Respond that no matching error was found in the knowledge base."
            )

        context_blocks = []
        for index, hit in enumerate(hits, start=1):
            title = hit["metadata"].get("title", "Unknown")
            source = hit["metadata"].get("source", "")
            context_blocks.append(
                f"[Document {index}]\nTitle: {title}\nSource: {source}\n{hit['text']}"
            )

        context = "\n\n".join(context_blocks)
        return (
            f"{SYSTEM_PROMPT}\n\n"
            f"Knowledge base context:\n{context}\n\n"
            f"User question: {question}\n\n"
            "Provide your answer in this structure:\n"
            "1. Error summary\n"
            "2. Likely causes\n"
            "3. Recommended solutions\n"
            "4. Source references"
        )

    def ask(self, question: str, top_k: int = TOP_K) -> RAGResponse:
        hits = self.retrieve(question, top_k=top_k)
        prompt = self._build_prompt(question, hits)

        response = self.client.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
        answer = response["message"]["content"]

        unique_sources: list[dict] = []
        seen_titles: set[str] = set()
        for hit in hits:
            title = hit["metadata"].get("title", "")
            if title and title not in seen_titles:
                seen_titles.add(title)
                unique_sources.append(hit["metadata"])

        return RAGResponse(
            answer=answer,
            sources=unique_sources,
            contexts=[hit["text"] for hit in hits],
        )

    def check_ollama(self) -> tuple[bool, str]:
        from config import EMBEDDING_MODEL

        try:
            models = self.client.list()
            model_names = [m.model for m in models.models]
            missing = [
                model
                for model in (OLLAMA_MODEL, EMBEDDING_MODEL)
                if not any(model in name for name in model_names)
            ]
            if missing:
                pull_cmds = " ".join(f"`ollama pull {m}`" for m in missing)
                return (
                    False,
                    f"Ollama is running but missing models: {', '.join(missing)}. "
                    f"Run: {pull_cmds}",
                )

            self.client.embed(model=EMBEDDING_MODEL, input="health check")
            return True, (
                f"Connected. Chat: {OLLAMA_MODEL}, Embeddings: {EMBEDDING_MODEL}"
            )
        except Exception as exc:
            return False, (
                f"Cannot use Ollama at {OLLAMA_HOST}. "
                f"Ensure `ollama serve` is running and models are pulled. Error: {exc}"
            )
