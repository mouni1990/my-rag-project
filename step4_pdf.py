# STEP 4: RAG on a real PDF with Llama 3, LangChain and ChromaDB.

import os

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

PDF_FILE = "thermo.pdf"
LAST_PAGE = 40          # Pages 41 to 51 are practice questions, so we skip them
DATABASE_FOLDER = "thermo_db"
MODEL = "llama3:latest"
CHUNKS_TO_FIND = 4


# nomic-embed-text works best with these two labels (we used them in step 2 too)
class NomicEmbeddings(OllamaEmbeddings):
    def embed_documents(self, texts):
        return super().embed_documents(["search_document: " + text for text in texts])

    def embed_query(self, text):
        return super().embed_documents(["search_query: " + text])[0]


embeddings = NomicEmbeddings(model="nomic-embed-text")

# ---------- PART A: Build the database (only the first time) ----------
if os.path.exists(DATABASE_FOLDER):
    print("Opening the saved database...")
    database = Chroma(
        persist_directory=DATABASE_FOLDER,
        embedding_function=embeddings,
    )
else:
    print("Reading the PDF. This happens only once...")
    pages = PyPDFLoader(PDF_FILE).load()[:LAST_PAGE]

    # Chunks of up to 1000 characters. The 200 overlap keeps ideas from being cut in half
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(pages)
    print("Pages:", len(pages), " Chunks:", len(chunks))

    database = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DATABASE_FOLDER,
    )

# ---------- PART B: Connect to Llama 3 ----------
llm = ChatOllama(model=MODEL, temperature=0)

# ---------- PART C: Ask questions until you type quit ----------
print("Ask about the PDF. Type quit to stop.")

while True:
    question = input("\nYour question: ").strip()
    if question.lower() == "quit":
        break
    if question == "":
        continue

    # R = Retrieval
    found_chunks = database.similarity_search(question, k=CHUNKS_TO_FIND)

    # A = Augmented (the same idea as your winning Prompt 2)
    context = "\n\n".join(chunk.page_content for chunk in found_chunks)
    prompt = f"""You help a student understand their study notes.
Use only the study notes below. Do not add outside facts.

Study notes:
{context}

Question: {question}

Reply in exactly this format:
Quote: copy the sentences from the notes that answer the question, or write NONE
Answer: use the quote to answer the question in simple words.
If the quote is NONE, write "I can't find that in the notes."
"""

    # G = Generation
    answer = llm.invoke(prompt)

    # PyPDFLoader counts pages from 0, so we add 1
    print("Pages used:", [chunk.metadata["page"] + 1 for chunk in found_chunks])
    print(answer.content)
