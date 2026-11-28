
import faiss
import numpy as np


def create_vector_store(embeddings):

    # Convert embeddings to float32
    embeddings = np.array(
        embeddings,
        dtype="float32"
    )

    # Get vector dimensions
    dimension = embeddings.shape[1]

    # Create FAISS index
    index = faiss.IndexFlatL2(dimension)

    # Store vectors in FAISS
    index.add(embeddings)

    return index


def search_similar_chunks(index, query_embedding, chunks, top_k=2):

    query_embedding = np.array(
        [query_embedding],
        dtype="float32"
    )

    # Search for nearest vectors
    distances, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for i, distance in zip(indices[0], distances[0]):

        if i != -1:
            results.append({
                "chunk": chunks[i],
                "distance": float(distance)
            })

    return results
