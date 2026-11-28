
from pdf_processor import extract_text_from_pdf
from chunking import split_text_into_chunks
from embeddings import generate_embeddings, model
from vector_store import create_vector_store, search_similar_chunks
from llm import generate_answer

# Step 1: Extract PDF text
pdf_text = extract_text_from_pdf("sample.pdf")

print("PDF extraction completed!")

# Step 2: Create chunks
chunks = split_text_into_chunks(
    pdf_text,
    chunk_size=500,
    chunk_overlap=50
)

print("Total chunks:", len(chunks))

# Step 3: Generate document embeddings
vectors = generate_embeddings(chunks)

print("Embeddings generated:", vectors.shape)

# Step 4: Create FAISS index
index = create_vector_store(vectors)

print("FAISS vector store created!")

# Step 5: Ask a question
question = input("\nAsk a question about your PDF: ")

# Step 6: Generate query embedding
query_embedding = model.encode(question)

# Step 7: Retrieve relevant chunks
results = search_similar_chunks(
    index,
    query_embedding,
    chunks,
    top_k=2
)

# Step 8: Combine retrieved chunks
context = "\n\n".join(
    result["chunk"] for result in results
)

# Step 9: Generate answer using Groq
answer = generate_answer(question, context)

# Step 10: Display AI answer
print("\nAI GENERATED ANSWER:")
print("--------------------")
print(answer)