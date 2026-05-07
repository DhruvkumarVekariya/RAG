import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from rag_assistant import answer_query, build_vector_store, load_vector_store


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="PDF-based RAG assistant")
    parser.add_argument("--pdf", required=True, help="Path to the source PDF file")
    parser.add_argument("--query", required=True, help="Question to ask the assistant")
    parser.add_argument(
        "--persist-dir",
        default=os.getenv("PERSIST_DIRECTORY", "./chroma_db"),
        help="Directory where ChromaDB stores vectors",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force a rebuild of the PDF vector index",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    persist_dir = Path(args.persist_dir)
    if args.rebuild or not persist_dir.exists() or not any(persist_dir.iterdir()):
        print(f"\n🆕 Building new index and persisting to {persist_dir}...\n")
        vectordb = build_vector_store(pdf_path, persist_dir)
    else:
        print(f"\n📚 Loading existing ChromaDB index from {persist_dir}...\n")
        vectordb = load_vector_store(persist_dir)

    print(f"Asking: {args.query}\n")
    result = answer_query(vectordb, args.query)

    print("=== Answer ===")
    print(result["result"].strip())
    print("\n=== Sources ===")
    for doc in result.get("source_documents", []):
        source = doc.metadata.get("source", "unknown")
        preview = doc.page_content[:250].replace("\n", " ")
        print(f"- {source}: {preview}...")


if __name__ == "__main__":
    main()
