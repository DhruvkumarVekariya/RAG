import os
from pathlib import Path
from typing import List

from chromadb.config import Settings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFaceHub, HuggingFacePipeline, OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from pypdf import PdfReader

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_HF_MODEL = "google/flan-t5-small"


def load_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages: List[str] = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text()
        if page_text:
            pages.append(f"Page {page_number}:\n" + page_text)

    return "\n\n".join(pages)


def split_text(text: str) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(text)
    return [Document(page_content=chunk, metadata={"source": f"chunk-{idx + 1}"}) for idx, chunk in enumerate(chunks)]


def get_local_llm():
    try:
        from transformers import pipeline as hf_pipeline
    except ImportError as exc:
        raise RuntimeError(
            "No LLM configured. Set HUGGINGFACEHUB_API_TOKEN or OPENAI_API_KEY in your environment, "
            "or install transformers for local inference."
        ) from exc

    model_id = os.getenv("HUGGINGFACEHUB_MODEL", DEFAULT_HF_MODEL)
    pipe = hf_pipeline("text-generation", model=model_id, device=-1)
    return HuggingFacePipeline(pipeline=pipe, model_kwargs={"temperature": 0.0, "max_new_tokens": 512})


def get_llm():
    if os.getenv("HUGGINGFACEHUB_API_TOKEN"):
        model_id = os.getenv("HUGGINGFACEHUB_MODEL", DEFAULT_HF_MODEL)
        return HuggingFaceHub(repo_id=model_id, model_kwargs={"temperature": 0.0, "max_length": 512})

    if os.getenv("OPENAI_API_KEY"):
        return OpenAI(temperature=0.0)

    print("⚠️ No external LLM credentials found; using local HuggingFace model.")
    return get_local_llm()


def build_vector_store(pdf_path: Path, persist_directory: Path) -> Chroma:
    persist_directory.mkdir(parents=True, exist_ok=True)
    print(f"📄 Loading PDF from {pdf_path}")
    text = load_pdf_text(pdf_path)
    if not text.strip():
        raise ValueError(f"No text could be extracted from {pdf_path}")

    print("✂️  Splitting text into chunks...")
    documents = split_text(text)

    print("🧠 Creating embeddings and storing vectors in ChromaDB...")
    embeddings = HuggingFaceEmbeddings(model_name=DEFAULT_EMBEDDING_MODEL)

    persist_path = str(persist_directory.absolute())
    vectordb = Chroma.from_documents(
        documents,
        embeddings,
        persist_directory=persist_path,
        collection_name="rag_documents"
    )
    print(f"✅ Vector store persisted to {persist_path}")
    return vectordb


def load_vector_store(persist_directory: Path) -> Chroma:
    persist_path = str(persist_directory.absolute())
    print(f"📂 Loading ChromaDB from {persist_path}")
    embeddings = HuggingFaceEmbeddings(model_name=DEFAULT_EMBEDDING_MODEL)
    vectordb = Chroma(
        persist_directory=persist_path,
        embedding_function=embeddings,
        collection_name="rag_documents"
    )
    print(f"✅ Vector store loaded from {persist_path}")
    return vectordb


def answer_query(vectordb: Chroma, query: str, k: int = 4):
    print(f"🔍 Searching for top {k} relevant chunks...")
    llm = get_llm()
    retriever = vectordb.as_retriever(search_kwargs={"k": k})

    # Use the new LCEL approach for LangChain 1.x
    template = """Use the following pieces of context to answer the question at the end.
    If you don't know the answer, just say that you don't know, don't try to make up an answer.

    {context}

    Question: {question}
    Answer:"""

    prompt = PromptTemplate.from_template(template)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    result = chain.invoke(query)
    source_documents = retriever.invoke(query)
    return {"result": result, "source_documents": source_documents}
