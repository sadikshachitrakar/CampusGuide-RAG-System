from campusguide.retriever import retrieve_docs


def test_retrieve_docs_returns_list():
    docs = retrieve_docs("Data Science", k=1)
    assert isinstance(docs, list)
