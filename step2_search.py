# STEP 2: Cut the document into chunks and find the best ones for a question.
# There is no chat model here yet. This is only the "search" part of RAG.

import chromadb
import ollama

EMBED_MODEL = "nomic-embed-text"

# 1. Read the document
with open("notes.txt", encoding="utf-8") as file:
    text = file.read()

# 2. Cut it into chunks. Each blank line starts a new chunk
chunks = text.strip().split("\n\n")
print("Number of chunks:", len(chunks))

# 3. Turn every chunk into an embedding (a list of numbers that holds its meaning)
chunk_vectors = ollama.embed(
    model=EMBED_MODEL,
    input=["search_document: " + chunk for chunk in chunks],
).embeddings
print("Numbers in one embedding:", len(chunk_vectors[0]))

# 4. Save the chunks and their embeddings in ChromaDB
database = chromadb.Client()
collection = database.create_collection("handbook")
collection.add(
    ids=[str(number) for number in range(len(chunks))],
    documents=chunks,
    embeddings=chunk_vectors,
)

# 5. Turn the question into an embedding, then find the 2 closest chunks
question = "How much time off do I get?"
question_vector = ollama.embed(
    model=EMBED_MODEL,
    input="search_query: " + question,
).embeddings
results = collection.query(query_embeddings=question_vector, n_results=2)

print("\nQuestion:", question)
for chunk in results["documents"][0]:
    print("\n--- Found chunk ---")
    print(chunk)
