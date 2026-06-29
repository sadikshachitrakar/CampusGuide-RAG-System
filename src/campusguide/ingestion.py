from pathlib import Path

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredURLLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_web_documents(urls: list[str]) -> list[Document]:
    if not urls:
        return []
    loader = UnstructuredURLLoader(urls=urls)
    return loader.load()


def load_local_documents(data_dir: Path) -> list[Document]:
    data_dir.mkdir(parents=True, exist_ok=True)
    documents: list[Document] = []

    for path in sorted(data_dir.iterdir()):
        if path.is_dir():
            continue

        suffix = path.suffix.lower()

        if suffix == ".pdf":
            loader = PyPDFLoader(str(path))
        elif suffix == ".docx":
            loader = Docx2txtLoader(str(path))
        elif suffix == ".txt":
            loader = TextLoader(str(path), encoding="utf-8")
        else:
            continue

        loaded = loader.load()
        for doc in loaded:
            doc.metadata["source"] = doc.metadata.get("source", str(path))
        documents.extend(loaded)

    return documents


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 250,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)
