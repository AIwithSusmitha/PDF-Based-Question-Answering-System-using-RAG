from langchain_community.vectorstores import FAISS


def create_vector_store(documents, embeddings):
    """
    Create a FAISS vector database from document chunks.
    """

    vector_store = FAISS.from_documents(
        documents=documents,
        embedding=embeddings
    )

    return vector_store