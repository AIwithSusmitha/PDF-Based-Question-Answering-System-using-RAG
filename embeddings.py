from langchain_ollama import OllamaEmbeddings


def get_embeddings():
    """
    Returns the Ollama embedding model.
    """

    embeddings = OllamaEmbeddings(
        model="mxbai-embed-large"
    )

    return embeddings