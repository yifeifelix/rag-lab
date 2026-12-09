# A complete RAG system in one file

`rag_system.py` is the capstone of RAG Lab (Lesson 13): everything from lessons 1-9 in one
readable file, organised in the order a question travels through it.

| Section | Step | Lesson |
|---|---|---|
| 1 | load documents (`.jsonl`, `.md`, `.txt`, or a folder) | 1 |
| 2 | cut them into cards, each labelled with its document and section | 1 |
| 3 | meaning index (embeddings, saved to disk) | 2-3 |
| 4 | keyword index (BM25) | 4 |
| 5 | `Settings`: every knob in one place | all |
| 6 | rephrase the question (optional, Multi-Query) | 9 |
| 7 | search both ways and combine with Reciprocal Rank Fusion | 3-5 |
| 8 | re-rank the shortlist with a cross-encoder | 6 |
| 9 | write an answer from the cards only, with citations, or refuse | 7 |
| 10 | measure: recall@k, MRR and graded answers | 8 |

It does not depend on the course's `raglab` package, so you can copy this folder into any
project.

## Run it

Inside the RAG Lab container everything is already installed. Elsewhere:

```bash
pip install numpy sentence-transformers openai
```

From the project folder:

```bash
python capstone/rag_system.py ask "How do I copy a whole folder?"
python capstone/rag_system.py --docs path/to/your/notes/ ask "What did we decide about X?"
python capstone/rag_system.py eval                 # retrieval exam (needs qa.jsonl next to --docs)
python capstone/rag_system.py eval --answers       # also grade the writer's answers
python capstone/rag_system.py chat                 # ask one question after another
python capstone/rag_system.py --help               # all settings: --no-rerank, --multi-query, -k ...
```

The writer is any OpenAI-compatible chat endpoint, set with environment variables:
`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` and optionally `LLM_REASONING_EFFORT`. Without them,
`ask` shows the cards the writer would have received.

## Use it from Python

```python
import rag_system as rs

rag = rs.RAGSystem.from_path("my_notes/", settings=rs.Settings(k=3, use_reranker=False))
answer = rag.ask("When can I water my plot?")
print(answer)                 # answer, sources and timing
answer.trace                  # what happened at every step, including the exact prompt
```

The tests in `tests/test_capstone.py` run without any model or LLM.
