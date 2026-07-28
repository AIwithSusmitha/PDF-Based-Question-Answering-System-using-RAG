import os
import time
import pandas as pd

from sentence_transformers import SentenceTransformer, util

from rag.pdf_loader import load_pdfs
from rag.text_splitter import split_documents
from rag.embeddings import get_embeddings
from rag.vector_store import create_vector_store
from rag.chatbot import RAGChatbot


def main():

    print("=" * 60)
    print("          RAG Evaluation")
    print("=" * 60)

    # --------------------------------------------------
    # Load PDFs
    # --------------------------------------------------

    print("\nLoading PDFs...")

    pdf_folder = "uploaded_pdfs"

    if not os.path.exists(pdf_folder):
        print("uploaded_pdfs folder not found.")
        return

    pdf_paths = [
        os.path.join(pdf_folder, file)
        for file in os.listdir(pdf_folder)
        if file.endswith(".pdf")
    ]

    if len(pdf_paths) == 0:
        print("No PDF files found.")
        return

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
    # Embeddings
    # --------------------------------------------------

    print("\nLoading embedding model...")

    embeddings = get_embeddings()

    # --------------------------------------------------
    # Vector Store
    # --------------------------------------------------

    print("\nCreating FAISS vector store...")

    vector_store = create_vector_store(
        chunks,
        embeddings
    )

    chatbot = RAGChatbot(vector_store)

    # --------------------------------------------------
    # Sentence Similarity Model
    # --------------------------------------------------

    print("\nLoading Answer Similarity Model...")

    similarity_model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    # --------------------------------------------------
    # Load Questions
    # --------------------------------------------------

    if not os.path.exists("questions.csv"):
        print("\nquestions.csv not found.")
        return

    questions = pd.read_csv("questions.csv")

    required_columns = [
        "question",
        "expected_answer"
    ]

    for col in required_columns:

        if col not in questions.columns:
            print(f"\nMissing column: {col}")
            return

    total_similarity = 0
    total_time = 0
    evaluated = 0

    print("\nStarting Evaluation...\n")

    # --------------------------------------------------
    # Evaluation Loop
    # --------------------------------------------------

    for i, row in questions.iterrows():

        question = str(row["question"]).strip()
        expected_answer = str(row["expected_answer"]).strip()

        if question == "" or question.lower() == "nan":
            continue

        print("=" * 60)
        print(f"Question {i+1}/{len(questions)}")
        print("=" * 60)

        print("\nQuestion:")
        print(question)

        start = time.time()

        output = chatbot.ask(question)

        end = time.time()

        response_time = round(end - start, 2)

        total_time += response_time

        generated_answer = output["answer"]

        # --------------------------------------------------
        # Answer Similarity
        # --------------------------------------------------

        emb1 = similarity_model.encode(
            expected_answer,
            convert_to_tensor=True
        )

        emb2 = similarity_model.encode(
            generated_answer,
            convert_to_tensor=True
        )

        similarity = util.cos_sim(
            emb1,
            emb2
        ).item()

        similarity = round(similarity * 100, 2)

        total_similarity += similarity
        evaluated += 1

        # --------------------------------------------------
        # Display
        # --------------------------------------------------

        print("\nExpected Answer:\n")
        print(expected_answer)

        print("\nGenerated Answer:\n")
        print(generated_answer)

        print(f"\nAnswer Similarity : {similarity}%")

        print(f"Response Time     : {response_time} sec")

        print("\nRetrieved Sources:\n")

        if output["sources"]:

            for source in output["sources"]:

                print(
                    f"PDF          : {os.path.basename(source['source'])}"
                )

                print(
                    f"Page         : {source['page'] + 1}"
                )

                print(
                    f"Distance     : {source['distance']:.4f}"
                )

                print(
                    f"Re-rank Score: {source['rerank_score']:.4f}"
                )

                print("-" * 40)

        else:

            print("No relevant source found.")

        print()

    # --------------------------------------------------
    # Final Report
    # --------------------------------------------------

    if evaluated == 0:
        print("\nNo questions evaluated.")
        return

    average_similarity = round(
        total_similarity / evaluated,
        2
    )

    average_time = round(
        total_time / evaluated,
        2
    )

    print("\n")
    print("=" * 60)
    print("FINAL EVALUATION REPORT")
    print("=" * 60)

    print(f"Questions Evaluated : {evaluated}")
    print(f"Average Answer Similarity : {average_similarity}%")
    print(f"Average Response Time     : {average_time} sec")

    print("=" * 60)

    if average_similarity >= 90:
        print("\n★★★★★ Excellent Retrieval Performance")

    elif average_similarity >= 80:
        print("\n★★★★☆ Very Good Retrieval Performance")

    elif average_similarity >= 70:
        print("\n★★★☆☆ Good Retrieval Performance")

    elif average_similarity >= 60:
        print("\n★★☆☆☆ Average Retrieval Performance")

    else:
        print("\n★☆☆☆☆ Needs Improvement")


if __name__ == "__main__":
    main()