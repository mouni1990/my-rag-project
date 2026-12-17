# Ask My PDF: RAG with Llama 3, LangChain and ChromaDB

A Python program that answers questions about a PDF and shows which pages it searched. If the answer is not in the document, it is told to say so instead of guessing. Everything runs locally with Ollama, so no paid API is needed.

## How it works

PDF → chunks → embeddings → ChromaDB → the 4 closest chunks → Llama 3 → answer

- **Chunks:** The PDF is cut into small pieces, so the program can find and send only the parts that matter for a question.
- **Embeddings:** Each chunk is turned into a list of numbers that represents its meaning. Texts with similar meanings get similar numbers.
- **Retrieval:** The program finds the 4 chunks whose meaning is closest to the question.
- **Augmented:** Those chunks and the question are put together into one prompt.
- **Generation:** Llama 3 reads the prompt and writes an answer using those chunks.

## Tools

| Tool | Job |
|---|---|
| Llama 3 (Ollama) | Writes the answer |
| nomic-embed-text (Ollama) | Turns text into embeddings |
| LangChain | Loads and splits the PDF, connects the parts |
| ChromaDB | Stores and searches the embeddings |

## How to run

1. Install [Ollama](https://ollama.com) and Python 3.9 or newer.
2. Download the models:

   ```
   ollama pull llama3
   ollama pull nomic-embed-text
   ```

3. Install the libraries:

   ```
   python3 -m venv venv
   source venv/bin/activate
   pip install langchain-ollama langchain-community langchain-chroma langchain-text-splitters chromadb pypdf
   ```

4. Put a PDF in this folder and name it `thermo.pdf`, or change `PDF_FILE` in `step4_pdf.py`. `LAST_PAGE` sets how many pages are read.
5. Run `python step4_pdf.py`.

## Testing

### Experiment: 2 models and 2 prompts

I asked 6 questions about a short made-up employee handbook, with every combination of model and prompt.

| Combination | Pass | Partial | Fail |
|---|---|---|---|
| Llama 3 + Prompt 1 | 4 | 1 | 1 |
| **Llama 3 + Prompt 2** | **6** | **0** | **0** |
| Llama 3.1 8B + Prompt 1 | 4 | 1 | 1 |
| Llama 3.1 8B + Prompt 2 | 6 | 0 | 0 |

- **Problem:** the search found the right text, but the model still said it could not find the answer.
- **Fix:** Prompt 2 asks the model to copy the matching sentence first and then answer.
- **Choice:** Llama 3, because Llama 3.1 added a detail that was not in the source ("ask your supervisor").

### Results on a 51-page PDF

I used pages 1 to 40 of a set of thermodynamics study notes. The PDF is not included here.

| # | Question | Type | Result |
|---|---|---|---|
| 1 | Why does dry ice sublime at normal pressure? | Explanation | Pass |
| 2 | Why does water have a high boiling point? | Explanation | Pass |
| 3 | What is the boiling point of water on Mt. Everest? | Fact in a table | Pass |
| 4 | Is frost freezing or deposition? | Choice | Pass |
| 5 | When does a real gas act most like an ideal gas? | Fact | Pass |
| 6 | Does food cook faster on a mountain because water boils at a lower temperature? | False idea in the question | Pass |
| 7 | What is entropy? | Not in the notes | Pass |
| 8 | Who discovered plasma? | Not in the notes | Partial |

**Total: 7 pass, 1 partial, 0 fail.**

Question 8 correctly ended with "I can't find that in the notes", but the model first answered a different question that was printed inside the PDF.

## Known limits

- The test sets are small (6 and 8 questions), so the scores are a first check, not proof.
- Questions printed inside the PDF can distract the model.
- The "Quote" is not always an exact copy. Sentences can come back in a different order.
- Calculations, diagrams and scanned pages were not tested.

## Next steps

- Separate the notes from the question more clearly in the prompt, then run all the tests again.
- Add a simple web page with Streamlit.
