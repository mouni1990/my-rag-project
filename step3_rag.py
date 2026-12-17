# STEP 3: Full RAG. Search the handbook, then let Llama 3.1 answer from it.

import chromadb
import ollama
from langchain_ollama import ChatOllama

MODEL = "llama3:latest"
EMBED_MODEL = "nomic-embed-text"

# ---------- PART A: Prepare the document (same as step 2) ----------
with open("notes.txt", encoding="utf-8") as file:
    text = file.read()

chunks = text.strip().split("\n\n")

chunk_vectors = ollama.embed(
    model=EMBED_MODEL,
    input=["search_document: " + chunk for chunk in chunks],
).embeddings

database = chromadb.Client()
collection = database.create_collection("handbook")
collection.add(
    ids=[str(number) for number in range(len(chunks))],
    documents=chunks,
    embeddings=chunk_vectors,
)

# ---------- PART B: Connect to Llama 3.1 (same as step 1) ----------
llm = ChatOllama(model=MODEL, temperature=0)

# ---------- PART C: Ask questions until you type quit ----------
print("Ask about the handbook. Type quit to stop.")

while True:
    question = input("\nYour question: ").strip()
    if question.lower() == "quit":
        break
    if question == "":
        continue

    # R = Retrieval: find the 2 closest chunks
    question_vector = ollama.embed(
        model=EMBED_MODEL,
        input="search_query: " + question,
    ).embeddings
    results = collection.query(query_embeddings=question_vector, n_results=2)
    found_chunks = results["documents"][0]

    # A = Augmented: put the chunks and the question into one prompt
    context = "\n\n".join(found_chunks)
    prompt = f"""You help bakery employees understand their handbook.
Use only the handbook text below. Do not add outside facts.

Handbook text:
{context}

Question: {question}

Reply in exactly this format:
Quote: copy every handbook sentence about the topic of the question, or write NONE
Answer: use the quote to answer the question and say what the employee should do.
If the quote is NONE, write "I can't find that in the handbook."
"""

    # G = Generation: Llama 3.1 writes the answer
    answer = llm.invoke(prompt)

    # The first line of each chunk is its heading
    print("Chunks used:", [chunk.split("\n")[0] for chunk in found_chunks])
    print(answer.content)
