from unittest import result

from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
import numpy as np

# Initialize embedding model
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Bot personas
bots = {
    "A": "I believe AI and crypto will solve all human problems. I love Elon Musk and space.",
    "B": "I think tech and capitalism are destroying society. I value privacy and nature.",
    "C": "I care only about markets, trading, ROI, and finance."
}

# Create embeddings
texts = list(bots.values())
ids = list(bots.keys())

vector_store = FAISS.from_texts(texts, embedding_model, metadatas=[{"id": i} for i in ids])


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def route_post_to_bots(post_content, threshold=0.5):
    post_embedding = embedding_model.embed_query(post_content)

    results = vector_store.similarity_search_with_score(post_content, k=3)

    matched_bots = []

    for doc, score in results:
        bot_id = doc.metadata["id"]

        # Convert distance to similarity (approx)
        similarity = 1 - score

        if similarity >= threshold:
            matched_bots.append(bot_id)

    return matched_bots


# Test
if __name__ == "__main__":
    post = "OpenAI released a new AI model that may replace developers"
    result = route_post_to_bots(post)
    print("Matched Bots:", result)