# STEP 3 TEST: Run the same 6 questions with 2 models and 2 prompts.
# You read the answers and decide PASS or FAIL.

import chromadb
import ollama
from langchain_ollama import ChatOllama

MODELS = ["llama3:latest", "llama3.1:8b"]
EMBED_MODEL = "nomic-embed-text"

# Each test is a question and the answer we expect
TESTS = [
    ("Can I get a discount on a birthday cake?", "No"),
    ("I feel sick. Should I send an email?", "No, call the shift manager before 6 am"),
    ("How many vacation days do I get?", "12 paid days (full-time)"),
    ("What shoes should I wear?", "Closed shoes, non-slip sole"),
    ("Do you have parking?", "Can't find it"),
    ("What is RAG?", "Can't find it"),
]

# Prompt 1 is the one you use now in step3_rag.py
PROMPT_1 = """You help bakery employees understand their handbook.
Use only the handbook text below. Do not add outside facts.

If the text has a rule about the topic, apply that rule to the question,
even if the wording is different. Explain the rule in one sentence.

Only if the text says nothing about the topic, say:
"I can't find that in the handbook."

Handbook text:
{context}

Question: {question}"""

# Prompt 2 asks the model to find the sentence first, and then answer
PROMPT_2 = """You help bakery employees understand their handbook.
Use only the handbook text below. Do not add outside facts.

Handbook text:
{context}

Question: {question}

Reply in exactly this format:
Quote: copy every handbook sentence about the topic of the question, or write NONE
Answer: use the quote to answer the question and say what the employee should do.
If the quote is NONE, write "I can't find that in the handbook."
"""

PROMPTS = {"Prompt 1": PROMPT_1, "Prompt 2": PROMPT_2}

# Prepare the document (same as step 2)
with open("notes.txt", encoding="utf-8") as file:
    chunks = file.read().strip().split("\n\n")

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


def find_context(question):
    """Return the 2 closest chunks as one piece of text."""
    question_vector = ollama.embed(
        model=EMBED_MODEL,
        input="search_query: " + question,
    ).embeddings
    results = collection.query(query_embeddings=question_vector, n_results=2)
    return "\n\n".join(results["documents"][0])


# Run every test with every model and prompt, and save it all in a file
with open("test_results.txt", "w", encoding="utf-8") as report:
    for model in MODELS:
        llm = ChatOllama(model=model, temperature=0)
        for prompt_name, prompt in PROMPTS.items():
            title = f"\n========== {model} + {prompt_name} =========="
            print(title)
            report.write(title + "\n")

            for number, (question, expected) in enumerate(TESTS, start=1):
                context = find_context(question)
                answer = llm.invoke(prompt.format(context=context, question=question))
                result = (
                    f"\n{number}. {question}\n"
                    f"Expected: {expected}\n"
                    f"Got: {answer.content.strip()}"
                )
                print(result)
                report.write(result + "\n")

print("\nDone. The results are saved in test_results.txt")
