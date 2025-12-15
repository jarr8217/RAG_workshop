'''"""
RAG Dev Helper Bot

This script builds a simple Retrieval-Augmented Generation (RAG) system
using local text files, TF-IDF, and cosine similarity.

We will:
1. Load text files from the data/ folder
2. Split them into chunks
3. Convert text into vectors
4. Find the most relevant chunks for a question
5. Show the answer + sources
"""'''
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ========== Load and preprocess documents ==========
def load_documents():
    data_directory = Path(__file__).parent / "data"
    documents = []
    sources = []

    for path in data_directory.rglob("*.txt"):
        # Skip root-level .txt files like data/javascript.txt
        if path.parent == data_directory:
            continue

        try:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
        except Exception as e:
            print(f"Error reading {path}: {e}")
            continue

        if not text:
            continue

        documents.append(text)
        sources.append(str(path.relative_to(data_directory)))

    return documents, sources
        # ========== Prepare chunks with source material ==========


def chunk_text(text, chunk_size=800, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def prepare_chunks(documents, sources):
    all_chunks = []
    chunk_sources = []

    for doc, source in zip(documents, sources):
        chunks = chunk_text(doc)

        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            chunk_sources.append(f"{source} (chunk {i})")

    return all_chunks, chunk_sources

        # ========== TF-IDF Vectorization ==========


def vectorize_chunks(chunks):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(chunks)
    return vectorizer, vectors

        # ==========Retrieve relevant chunks ==========


def retrieve_chunks(question, vectorizer, vectors, chunks, sources, top_k=3):
    question_vec = vectorizer.transform([question])
    similarities = cosine_similarity(question_vec, vectors)[0]

    top_indices = np.argsort(similarities)[-top_k:][::-1]

    results = []
    for index in top_indices:
        results.append({
            "text": chunks[index],
            "source": sources[index],
            "score": float(similarities[index]),
        })

    return results

        # ========== Main function (chat-style interface)==========


def main():
    print("Loading documents...")
    documents, sources = load_documents()

    print("Preparing chunks...")
    chunks, chunk_sources = prepare_chunks(documents, sources)

    print("Vectorizing chunks...")
    vectorizer, vectors = vectorize_chunks(chunks)

    print("RAG Dev Helper Bot is ready! Type 'exit' to quit.")

    while True:
        question = input("\nEnter your question: ")

        if question.lower() == 'exit':
            break

        if not question:
            continue

        results = retrieve_chunks(
            question, vectorizer, vectors, chunks, chunk_sources, top_k=3)

        if not results or results[0]['score'] <= 0.1:
            print("No relevant information found.")
            continue

        print("\nTop relevant chunks:")
        print(results[0]['text'])

        print("\nSources:")
        for result in results:
            print(f"- {result['source']} (score: {result['score']:.2f})")


if __name__ == "__main__":
    main()
