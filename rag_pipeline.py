
from pdf_processor import extract_text_from_pdf
from chunking import split_text_into_chunks
from embeddings import generate_embeddings, model
from vector_store import create_vector_store, search_similar_chunks
from llm import generate_answer


def process_pdf(pdf_path):

    # Extract PDF text
    pdf_text = extract_text_from_pdf(pdf_path)

    # Split text into chunks
    chunks = split_text_into_chunks(
        pdf_text,
        chunk_size=500,
        chunk_overlap=50
    )

    if not chunks:
        raise ValueError("No readable text found in PDF.")

    # Generate embeddings
    vectors = generate_embeddings(chunks)

    # Create FAISS index
    index = create_vector_store(vectors)

    return index, chunks


def ask_question(question, index, chunks):

    # Generate question embedding
    query_embedding = model.encode(question)

    # Retrieve relevant chunks
    results = search_similar_chunks(
        index,
        query_embedding,
        chunks,
        top_k=2
    )

    # Combine retrieved context
    context = "\n\n".join(
        result["chunk"] for result in results
    )

    # Generate LLM response
    answer = generate_answer(question, context)

    return answer, results
