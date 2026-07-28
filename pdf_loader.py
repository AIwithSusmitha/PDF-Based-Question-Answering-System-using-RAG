from langchain_community.document_loaders import PyPDFLoader


def load_pdfs(pdf_paths):
    """
    Load multiple PDF files and return all pages as LangChain Documents.
    """

    documents = []

    for pdf_path in pdf_paths:
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()

        documents.extend(docs)

    return documents