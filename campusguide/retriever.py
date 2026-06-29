from langchain_core.documents import Document

from campusguide.config import settings
from campusguide.vectorstore import load_vectorstore


def get_retriever(k: int | None = None):
    vectorstore = load_vectorstore()
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k or settings.retriever_k},
    )


def retrieve_docs(query: str, k: int | None = None) -> list[Document]:
    try:
        retriever = get_retriever(k)
        return retriever.invoke(query)
    except Exception:
        return []


def format_docs(docs: list[Document]) -> str:
    if not docs:
        return ""

    blocks = []
    for index, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        page_text = f", page {page}" if page is not None else ""
        blocks.append(f"[Source {index}: {source}{page_text}]\n{doc.page_content}")

    return "\n\n".join(blocks)
