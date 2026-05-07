import os
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv

from rag_assistant import answer_query, build_vector_store, load_vector_store


def build_store(pdf_file, persist_dir):
    if pdf_file is None:
        return "❌ Upload a PDF to build the index."

    pdf_path = Path(pdf_file.name)
    pdf_path.write_bytes(pdf_file.read())
    persist_path = Path(persist_dir)
    build_vector_store(pdf_path, persist_path)
    return f"✅ Index built and persisted successfully to:\n{persist_path.resolve()}"


def ask_question(query, persist_dir):
    persist_path = Path(persist_dir)
    if not persist_path.exists() or not any(persist_path.iterdir()):
        return "No index found. Upload a PDF first and build the store."

    vectordb = load_vector_store(persist_path)
    result = answer_query(vectordb, query)
    answer = result["result"].strip()
    sources = "\n\n".join(
        [f"Source: {doc.metadata.get('source', 'unknown')}\n{doc.page_content[:400].replace(chr(10), ' ')}..." for doc in result.get("source_documents", [])]
    )
    return f"**Answer:**\n{answer}\n\n**Sources:**\n{sources}"


def main():
    load_dotenv()
    default_dir = os.getenv("PERSIST_DIRECTORY", "./chroma_db")

    with gr.Blocks() as demo:
        gr.Markdown("# PDF-based RAG Assistant")
        with gr.Row():
            pdf_input = gr.File(label="Upload PDF", file_types=[".pdf"])
            persist_dir = gr.Textbox(value=default_dir, label="ChromaDB persist directory")
        build_button = gr.Button("Build index")
        build_status = gr.Textbox(label="Build status", interactive=False)

        with gr.Row():
            query_input = gr.Textbox(label="Ask a question", lines=2)
            ask_button = gr.Button("Ask")
        answer_output = gr.Textbox(label="Answer & sources", lines=12)

        build_button.click(build_store, inputs=[pdf_input, persist_dir], outputs=[build_status])
        ask_button.click(ask_question, inputs=[query_input, persist_dir], outputs=[answer_output])

    demo.launch()


if __name__ == "__main__":
    main()
