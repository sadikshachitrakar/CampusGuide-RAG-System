from campusguide.config import settings
from campusguide.ingestion import load_local_documents, load_web_documents, split_documents
from campusguide.vectorstore import build_vectorstore

URLS = [
    "https://catalog.newhaven.edu/preview_program.php?catoid=34&poid=9596&returnto=2236",
]


def main():
    web_docs = load_web_documents(URLS)
    local_docs = load_local_documents(settings.data_dir)
    chunks = split_documents(web_docs + local_docs)
    build_vectorstore(chunks)
    print(f"Indexed {len(chunks)} chunks.")


if __name__ == "__main__":
    main()
