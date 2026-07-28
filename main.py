import os
from pathlib import Path

from rag.pdf_loader import load_pdfs
from rag.text_splitter import split_documents
from rag.embeddings import get_embeddings
from rag.vector_store import create_vector_store
from rag.chatbot import RAGChatbot


def get_pdf_files(folder="uploaded_pdfs"):
    """
    Get all PDF files from the uploaded_pdfs folder.
    """

    folder = Path(folder)

    if not folder.exists():
        raise FileNotFoundError(
            f"Folder '{folder}' not found."
        )

    pdf_files = list(folder.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            "No PDF files found in uploaded_pdfs."
        )

    return [str(pdf) for pdf in pdf_files]


def main():

    print("=" * 60)
    print("        Local RAG Chatbot (Ollama + FAISS)")
    print("=" * 60)

    # --------------------------------------------------
    # Load PDFs
    # --------------------------------------------------

    print("\nLoading PDFs...")

    pdf_paths = get_pdf_files()

    documents = load_pdfs(pdf_paths)

    print(f"Loaded {len(pdf_paths)} PDF(s).")
    print(f"Loaded {len(documents)} pages.")

    # --------------------------------------------------
    # Split Documents
    # --------------------------------------------------

    print("\nSplitting documents...")

    chunks = split_documents(documents)

    print(f"Created {len(chunks)} chunks.")

    # --------------------------------------------------
    # Load Embedding Model
    # --------------------------------------------------

    print("\nLoading embedding model...")

    embeddings = get_embeddings()

    # --------------------------------------------------
    # Create FAISS Vector Store
    # --------------------------------------------------

    print("\nCreating FAISS vector store...")

    vector_store = create_vector_store(
        chunks,
        embeddings
    )

    # --------------------------------------------------
    # Initialize Chatbot
    # --------------------------------------------------

    chatbot = RAGChatbot(vector_store)

    print("\nChatbot is Ready!")
    print("Type 'exit' to quit.\n")

    # --------------------------------------------------
    # Chat Loop
    # --------------------------------------------------

    while True:

        question = input("You : ").strip()

        if question.lower() == "exit":
            print("\nGoodbye!")
            break

        if question == "":
            continue

        result = chatbot.ask(question)

        print("\nAssistant:\n")
        print(result["answer"])

        # --------------------------------------------------
        # Display Retrieved Sources
        # --------------------------------------------------

        if (
            result["sources"]
            and result["answer"]
            != "I couldn't find this information in the uploaded documents."
        ):

            print("\nRetrieved Sources:\n")

            for source in result["sources"]:

                print(f"PDF          : {os.path.basename(source['source'])}")
                print(f"Page         : {source['page'] + 1}")
                print(f"Distance     : {source['distance']:.4f}")
                print(f"Re-rank Score: {source['rerank_score']:.4f}")
                print("-" * 45)

        else:

            print("\nNo relevant source found.")

        print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    main()