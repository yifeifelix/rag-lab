# RAG Lab

**Learn Retrieval-Augmented Generation step by step, in plain English.**

A hands-on course for beginners: fourteen lessons, each with an everyday analogy, a picture,
runnable code, an auto-checked exercise and links to the best community notebooks for going
deeper. No AI background needed - just Python basics.

![The library, the librarian and the writer](course/images/00_three_helpers.svg)

*The whole course uses one picture: a **library** of document cards, a **librarian** who finds the
right cards, and a **writer** who answers only from them - with footnotes.*

## What it looks like

| Read the lessons on the course website | Run the code and do the exercises in JupyterLab |
|---|---|
| ![Course website showing lesson 11 and its results](docs/screenshots/course-website.png) | ![JupyterLab with lesson 11 open as a notebook](docs/screenshots/jupyterlab.png) |

Every exercise is checked automatically: you get ✅ when it works, or ❌ with a hint, and
`⏳ not implemented yet` before you start.

<details>
<summary>More pictures from the lessons</summary>

![Combining two searches with Reciprocal Rank Fusion](course/images/05_rrf.svg)

![Two-stage retrieval with re-ranking](course/images/06_rerank.svg)

![The NLP learning path](course/images/12_learning_path.svg)

</details>

## What's inside

| You get | Where |
|---|---|
| Interactive lessons + exercises (JupyterLab) | `http://<this-mac>:8888` |
| Read-only course website | `http://<this-mac>:8000` |
| Lesson sources | `course/` (your editable copies live in `workspace/`) |
| Small, readable RAG library used by the lessons | `src/raglab/` |
| A complete RAG system in one file, to copy into your own projects | `capstone/` |
| Corpora and labelled questions | `data/python_docs/`, `data/policies/` |
| Community repos for deeper study (local only) | `references/` |

## Curriculum

| # | Lesson | Exercise |
|---|---|---|
| 0 | What is RAG? A full system in 10 lines | - |
| 1 | Documents and chunking | implement a fixed-size chunker |
| 2 | Embeddings | implement cosine similarity |
| 3 | Vector search | implement top-k |
| 4 | Keyword search with BM25 | implement IDF and the BM25 term score |
| 5 | Hybrid search with RRF | implement Reciprocal Rank Fusion |
| 6 | Re-ranking with a cross-encoder | tune the candidate pool |
| 7 | Generation from sources | write a grounded, citing, refusing prompt |
| 8 | Evaluation | implement Recall@k and MRR, build a leaderboard |
| 9 | Query transformations (Multi-Query, HyDE) | build query decomposition |
| 10 | Self-correcting and agentic RAG | evaluate CRAG vs. plain RAG |
| 11 | The bigger picture: where RAG sits in NLP | implement accuracy, sort text into topics three ways |
| 12 | Your NLP learning path (tokens, five study stages) | count tokens, make a study plan |
| 13 | **Capstone:** one complete RAG system in one file (`capstone/rag_system.py`) | pick settings, add a confidence gate, use your own documents |

Lessons 0-6 and 8 (retrieval parts) run fully offline: the embedding model
(`BAAI/bge-small-en-v1.5`) and re-ranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) are baked into
the image. Lessons 7-10 need a chat model through any OpenAI-compatible endpoint.

## Run it (OrbStack or Docker Desktop)

```bash
scripts/lab up        # build + start JupyterLab (8888) and the website (8000)
scripts/lab book      # execute all lessons and (re)build the website
scripts/lab refs      # clone / update the community repos into references/
```

`scripts/lab up` prints the JupyterLab URL including its access token (also: `scripts/lab token`).
Other commands: `down`, `status`, `logs`, `test`, `reset NN` (fresh copy of lesson NN).

### Connect a chat model

Edit `.env` (created from `.env.example` on first run):

```bash
LLM_BASE_URL=http://host.docker.internal:8317/v1   # e.g. cliproxyapi running in OrbStack
LLM_API_KEY=...                                     # a key from that proxy's config
LLM_MODEL=...                                       # a model id it serves
```

Then `scripts/lab up` again. In a notebook, `from raglab.llm import list_models; list_models()`
shows which models the endpoint offers.

### LAN access

By default both services listen on all interfaces so other computers on your network can open
`http://<this-mac-ip>:8888` (with the token) and `http://<this-mac-ip>:8000`. JupyterLab runs code,
so share its token only with people you trust, and never expose these ports to the internet.
Set `LAB_BIND_HOST=127.0.0.1` in `.env` to restrict both to this machine.

## Community repositories

The lessons are original. For deeper study they link to these repositories, which
`scripts/lab refs` clones into `references/` (git-ignored, for private study - several have no
open-source licence, so their content is never copied into this project):

- [NirDiamant/RAG_Techniques](https://github.com/NirDiamant/RAG_Techniques) - 40+ technique notebooks
- [langchain-ai/rag-from-scratch](https://github.com/langchain-ai/rag-from-scratch) - video series notebooks
- [mrdbourke/simple-local-rag](https://github.com/mrdbourke/simple-local-rag) - a full local pipeline in one notebook
- [KalyanKS-NLP/rag-zero-to-hero-guide](https://github.com/KalyanKS-NLP/rag-zero-to-hero-guide)
- [datawhalechina/all-in-rag](https://github.com/datawhalechina/all-in-rag) (Chinese)
- [GiovanniPasq/agentic-rag-for-dummies](https://github.com/GiovanniPasq/agentic-rag-for-dummies)
- [pguso/rag-from-scratch](https://github.com/pguso/rag-from-scratch)
- [IlyaRice/RAG-Challenge-2](https://github.com/IlyaRice/RAG-Challenge-2)
- [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG), [VectifyAI/PageIndex](https://github.com/VectifyAI/PageIndex)
- [jamwithai/production-agentic-rag-course](https://github.com/jamwithai/production-agentic-rag-course) - build a production RAG system week by week (capstone)
- [anthropics/claude-cookbooks](https://github.com/anthropics/claude-cookbooks) - includes the contextual retrieval guide (capstone; large: about 400 MB)

For the NLP learning path (lesson 12):

- [huggingface/course](https://github.com/huggingface/course) - the Hugging Face Transformers course
- [graykode/nlp-tutorial](https://github.com/graykode/nlp-tutorial) - classic NLP models in compact code
- [yandexdataschool/nlp_course](https://github.com/yandexdataschool/nlp_course) - a full university course (large: about 1 GB with slides)
- [karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero), [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)
- [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) - build a GPT step by step
- [mlabonne/llm-course](https://github.com/mlabonne/llm-course) - LLM roadmap and notebooks
- [bentrevett/pytorch-sentiment-analysis](https://github.com/bentrevett/pytorch-sentiment-analysis)
- [oxford-cs-deepnlp-2017/lectures](https://github.com/oxford-cs-deepnlp-2017/lectures) - lecture slides

## Data and licences

- `data/python_docs/` - docstrings of 45 Python 3.12 standard-library modules
  (Python Software Foundation License), regenerated by `scripts/build_corpus.py`.
  `qa.jsonl` holds 42 questions; each stores the exact supporting sentence, verified by the tests.
- `data/policies/` - a small fictional policy set (MIT) with superseded versions, look-alike
  regions and unanswerable questions, used to teach generation traps.
- Code: MIT (see `LICENSE`).

## Previous version

The earlier "RAG workbench" web app (FastAPI, ablation studies, audits) is archived unchanged in
`legacy/` for reference.
