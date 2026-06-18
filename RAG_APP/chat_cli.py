"""Terminal chat interface for the RAG pipeline."""

from rag import RAGPipeline
from vectorstore import VectorStore


def main() -> None:
    store = VectorStore()
    if store.document_count == 0:
        print("Knowledge base is empty. Run: python build_index.py")
        return

    pipeline = RAGPipeline(store)
    ok, status = pipeline.check_ollama()
    print(status)
    if not ok:
        return

    print("\nAutodesk Error Assistant (type 'exit' to quit)\n")
    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        result = pipeline.ask(question)
        print(f"\nAssistant:\n{result.answer}\n")
        if result.sources:
            print("Sources:")
            for source in result.sources:
                title = source.get("title", "Unknown")
                link = source.get("source", "")
                print(f"  - {title}")
                if link:
                    print(f"    {link}")
        print()


if __name__ == "__main__":
    main()
