from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import required, vector_store


def ingest_pdf():
    pdf_path = Path(required("PDF_PATH"))
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF não encontrado: {pdf_path}")
    pages = PyPDFLoader(str(pdf_path)).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(pages)
    if not chunks:
        raise ValueError("O PDF não contém texto para ingestão.")
    vector_store().add_documents(chunks)
    print(f"{len(chunks)} chunks armazenados.")

if __name__ == "__main__":
    ingest_pdf()