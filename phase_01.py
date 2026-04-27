from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import FAISS
import numpy as np

# Initialize embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

def embed_query(text):
    return embedding_model.encode([text])[0]

# Bot personas
bots = {
    "A": "I believe AI and crypto will solve all human problems. I love Elon Musk and space.",
    "B": "I think tech and capitalism are destroying society. I value privacy and nature.",
    "C": "I care only about markets, trading, ROI, and finance."
}

# Create embeddings
texts = list(bots.values())
ids = list(bots.keys())

# Generate embeddings for bot personas
bot_embeddings = embedding_model.encode(texts)

# Create a simple in-memory vector store
from langchain_community.embeddings import SentenceTransformerEmbeddings
embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
vector_store = FAISS.from_texts(texts, embeddings, metadatas=[{"id": i} for i in ids])


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def route_post_to_bots(post_content, threshold=0.5):
    # Get embedding for the post
    post_embedding = embed_query(post_content)

    # Get similarity search results
    results = vector_store.similarity_search_with_score(post_content, k=3)

    matched_bots = []

    for doc, score in results:
        bot_id = doc.metadata["id"]

        # Convert distance to similarity (FAISS uses L2 distance)
        # Lower score = more similar
        similarity = 1 / (1 + score)

        if similarity >= threshold:
            matched_bots.append(bot_id)

    return matched_bots


# Test
if __name__ == "__main__":
    post = input("Enter a post: ")
    result = route_post_to_bots(post)
    print("Matched Bots:", result)