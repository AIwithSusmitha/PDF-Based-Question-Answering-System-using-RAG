from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from sentence_transformers import CrossEncoder


class RAGChatbot:

    def __init__(self, vector_store):

        self.vector_store = vector_store

        # Ollama LLM
        self.llm = ChatOllama(
            model="qwen2.5:7b",
            temperature=0
        )

        # Cross Encoder Re-ranker
        print("Loading Re-ranker...")

        self.reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

        # FAISS Distance Threshold
        self.threshold = 0.75

        # Prompt Template
        self.prompt = ChatPromptTemplate.from_template(
            """
You are an expert Retrieval-Augmented Generation (RAG) Assistant.

STRICT RULES:

1. Answer ONLY using the provided context.
2. Never use outside knowledge.
3. Never hallucinate.
4. Never guess.
5. If the answer is NOT explicitly available in the context, reply EXACTLY:

I couldn't find this information in the uploaded documents.

6. Explain naturally in your own words.
7. Do NOT copy large paragraphs.
8. Combine information from multiple chunks when needed.

Context:
{context}

Question:
{question}

Answer:
"""
        )

    def ask(self, question):

        # --------------------------------------------------
        # Retrieve Top 20 Chunks
        # --------------------------------------------------

        results = self.vector_store.similarity_search_with_score(
            question,
            k=20
        )

        if not results:
            return {
                "question": question,
                "answer": "I couldn't find this information in the uploaded documents.",
                "contexts": [],
                "confidence": 0,
                "sources": [],
                "retrieved_docs": []
            }

        # --------------------------------------------------
        # Cross Encoder Re-ranking
        # --------------------------------------------------

        pairs = [
            (question, doc.page_content)
            for doc, _ in results
        ]

        rerank_scores = self.reranker.predict(pairs)

        reranked = []

        for (doc, distance), score in zip(results, rerank_scores):

            reranked.append({
                "doc": doc,
                "distance": float(distance),
                "rerank": float(score)
            })

        # Highest rerank score first
        reranked.sort(
            key=lambda x: x["rerank"],
            reverse=True
        )

        # Keep Top 5
        reranked = reranked[:5]

        # --------------------------------------------------
        # Remove Duplicate Chunks + Threshold Filtering
        # --------------------------------------------------

        seen = set()
        filtered = []

        for item in reranked:

            doc = item["doc"]

            key = (
                doc.metadata.get("source"),
                doc.metadata.get("page"),
                doc.page_content
            )

            if key in seen:
                continue

            seen.add(key)

            if item["distance"] <= self.threshold:
                filtered.append(item)

        if len(filtered) == 0:
            return {
                "question": question,
                "answer": "I couldn't find this information in the uploaded documents.",
                "contexts": [],
                "confidence": 0,
                "sources": [],
                "retrieved_docs": []
            }

        # --------------------------------------------------
        # Build Context
        # --------------------------------------------------

        context = ""

        contexts = []

        sources = []

        retrieved_docs = []

        best_distance = min(
            item["distance"]
            for item in filtered
        )

        retrieval_score = round(
            max(0, (1 - best_distance) * 100),
            2
        )

        for item in filtered:

            doc = item["doc"]

            context += doc.page_content + "\n\n"

            contexts.append(doc.page_content)

            retrieved_docs.append(doc)

            sources.append({
                "source": doc.metadata.get("source", "Unknown"),
                "page": doc.metadata.get("page", 0),
                "distance": round(item["distance"], 4),
                "rerank_score": round(item["rerank"], 4)
            })

        # --------------------------------------------------
        # Ask Ollama
        # --------------------------------------------------

        prompt = self.prompt.format(
            context=context,
            question=question
        )

        response = self.llm.invoke(prompt)

        answer = response.content.strip()

        # --------------------------------------------------
        # Safety Check
        # --------------------------------------------------

        if not answer:
            answer = (
                "I couldn't find this information in the uploaded documents."
            )

        # --------------------------------------------------
        # Return
        # --------------------------------------------------

        return {
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "confidence": retrieval_score,
            "sources": sources,
            "retrieved_docs": retrieved_docs
        }