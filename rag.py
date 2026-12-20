
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


KNOWLEDGE_DIR = Path(__file__).parent / "knowledge_base"


def load_knowledge():
    """Load text documents from the knowledge base."""

    KNOWLEDGE_DIR.mkdir(exist_ok=True)

    documents = []

    for file in KNOWLEDGE_DIR.glob("*.txt"):

        try:
            content = file.read_text(encoding="utf-8")

            if content.strip():
                documents.append((file.name, content))

        except Exception:
            continue

    return documents


def split_into_chunks(text, chunk_size=180, overlap=35):
    """Split documents into overlapping word chunks."""

    words = text.split()
    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def retrieve_knowledge(question, top_k=4):
    """
    Retrieve relevant financial knowledge using TF-IDF
    and cosine similarity.
    """

    documents = load_knowledge()

    if not documents:
        return []

    chunks = []

    for filename, content in documents:

        for chunk in split_into_chunks(content):

            chunks.append({
                "source": filename,
                "text": chunk
            })

    if not chunks:
        return []

    corpus = [item["text"] for item in chunks]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=12000
    )

    try:

        document_vectors = vectorizer.fit_transform(corpus)

        question_vector = vectorizer.transform([question])

        similarities = cosine_similarity(
            question_vector,
            document_vectors
        ).flatten()

        ranked = similarities.argsort()[::-1][:top_k]

        results = []

        for index in ranked:

            score = float(similarities[index])

            if score > 0:

                results.append({
                    "source": chunks[index]["source"],
                    "text": chunks[index]["text"],
                    "score": score
                })

        return results

    except ValueError:
        return []


def build_rag_context(question, top_k=4):
    """Prepare retrieved passages for the language model."""

    results = retrieve_knowledge(question, top_k)

    if not results:
        return "No relevant knowledge documents were retrieved.", []

    context = []

    for i, item in enumerate(results, start=1):

        context.append(
            f"""
            SOURCE {i}: {item['source']}
            RELEVANCE: {item['score']:.3f}
            CONTENT:
            {item['text']}
            """
        )

    return "\n\n".join(context), results
