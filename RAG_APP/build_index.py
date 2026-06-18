from vectorstore import VectorStore


def main() -> None:
    store = VectorStore()
    count = store.build_index(reset=True)
    print(f"Indexed {count} chunks from knowledge base into {store.collection.name}.")


if __name__ == "__main__":
    main()
