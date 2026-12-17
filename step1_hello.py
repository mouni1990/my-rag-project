# STEP 1: Send one question to the AI model on your computer.

from langchain_ollama import ChatOllama

# Change this name to match what "ollama list" shows on your computer
MODEL = "llama3:latest"

# Connect to the model. temperature=0 means steady, less random answers
llm = ChatOllama(model=MODEL, temperature=0)

question = "How many vacation days do Sunrise Bakery employees get?"

# Send the question and wait for the answer
answer = llm.invoke(question)

print("Question:", question)
print("Answer:", answer.content)

