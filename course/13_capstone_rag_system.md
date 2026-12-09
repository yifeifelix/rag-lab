---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Lesson 13 · Capstone: one complete RAG system you can take home

> **In one sentence:** every piece you built in lessons 1-9 now goes into **one file** -
> a complete, working RAG system that you can read from top to bottom, run from the command
> line, measure, and point at your own documents.

**Time:** about 90 minutes · **Needs:** the AI writer for parts 3-5 (parts 1-2 work without it) ·
**You will:** follow one question through the whole system, test it on tricky questions,
measure which parts earn their place, and make it more careful.

---

## Opening day at the library

So far you practised every job **on its own**, like a new library team in training:

- one day you cut books into cards (lesson 1),
- another day you taught the librarian to search by meaning (lessons 2-3) and by keywords (lesson 4),
- then to combine both lists (lesson 5) and to take a careful second look (lesson 6),
- then you trained the writer to answer only from the cards, with footnotes (lesson 7),
- you set an exam to grade the team (lesson 8),
- and you taught the librarian to rephrase vague questions (lesson 9).

Today the library **opens its doors**. Real visitors come in, and all the helpers must work
together, one after another, for every single question. That's what a complete RAG system is.

There are two kinds of work:

| | When | What happens | Lessons |
|---|---|---|---|
| 🏗️ **Building the library** | **once**, before opening (and again when documents change) | load documents → cut into cards → make a meaning index and a keyword index | 1, 2, 3, 4 |
| 🙋 **Serving a visitor** | **every** question | (rephrase) → search two ways → combine → re-rank → write a cited answer | 9, 3-5, 6, 7 |
| 📏 **Checking the service** | whenever you change something | run the exam, compare scores | 8 |

![The complete RAG system](images/13_capstone.svg)

*Top: building the library happens once. Bottom: every question travels left to right. The
grey numbers are the lessons where you learned each step.*

---

## Where the code lives

The whole system is **one file**: `capstone/rag_system.py` (about 600 lines, many of them
plain-English comments). Open it now from the file panel on the left - it's in the `capstone` folder - and
keep it open next to this lesson.

Three things make it different from the code in earlier lessons:

1. **It doesn't use the course's `raglab` helpers.** Every piece is written out in the file
   itself, so you can copy the `capstone` folder into any project and it just works.
2. **It's organised in the order a question travels**, with numbered sections. Section 2 is
   "cut into cards", section 8 is "re-rank", and so on.
3. **It has a command line**, so you can use it without a notebook at all.

The first box loads the file so we can use it here, and makes a small helper, `show_code`,
that prints any part of the real file - so what you read in this lesson is always exactly
what's in the file.

```{code-cell} ipython3
import inspect, json, sys, time
from pathlib import Path

import pandas as pd
from IPython.display import Code, display

# Find the project folder (this works from course/ and from workspace/).
project = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "capstone" / "rag_system.py").exists())
sys.path.insert(0, str(project / "capstone"))
import rag_system as rs

def show_code(thing):
    """Show the real source code of a function or class from rag_system.py."""
    return Code(inspect.getsource(thing), language="python")

print("Loaded capstone/rag_system.py")
```

### Every setting in one place

Each knob you met in the course is a **setting** - one line each, with the lesson it comes
from. Changing the system later means changing these values, not rewriting code.

```{code-cell} ipython3
show_code(rs.Settings)
```

**What you should see:** a short list - card size and overlap (lesson 1), which models to use
(lessons 2 and 6), switches to turn meaning search, keyword search, re-ranking and multi-query
on or off, and how many cards the writer gets (`k`).

---

## Part 1 · Building the library (once)

### Step 1 · Load the documents

`load_documents` accepts three kinds of input, so the system works with whatever you have:

| You give it | It reads |
|---|---|
| a `.jsonl` file | one document per line, like the course's `data/python_docs/documents.jsonl` |
| one `.md` or `.txt` file | that file |
| a folder | every `.md` and `.txt` file inside it, including sub-folders |

```{code-cell} ipython3
docs = rs.load_documents(project / "data" / "python_docs" / "documents.jsonl")
print(len(docs), "documents. The first one is:", docs[0].doc_id, "-", docs[0].title)
```

### Step 2 · Cut them into cards - and keep the headings

Here is the card-cutter. Read the docstring first; it says the three rules in plain words.

```{code-cell} ipython3
show_code(rs.split_into_cards)
```

The three rules, in everyday terms:

1. **Never mix two chapters on one card.** A new heading always starts a new card - like
   never stapling the end of one recipe to the start of the next.
2. **Pack whole paragraphs.** A paragraph is a natural "unit of meaning", so we fill a card
   with whole paragraphs until it is full.
3. **Only cut a paragraph if it's too big for any card** - and then with overlap (lesson 1),
   so no sentence is lost at the cut.

There's one more detail, and it's the most important one: **every card remembers which
document and which section it came from** (its `label`). Watch:

```{code-cell} ipython3
example = rs.Document("demo", "json", """# json

## json.dumps

Serialize ``obj`` to a JSON formatted ``str``.

## json.loads

Deserialize ``s`` to a Python object.""")

for card in rs.split_into_cards(example, size=800, overlap=100):
    print(f"{card.card_id:8s} label = {card.label!r:28s} text = {card.text!r}")
```

**What you should see:** two cards - the heading `# json` has no text of its own, so it makes
no card. The card with the text *"Serialize obj to a JSON formatted str"* has the label
**`json > json.dumps`**.

#### A real bug we hit while building this lesson

The first version of this file did **not** keep the headings. We asked *"How do I turn a Python
dict into a JSON string?"* - and the writer answered **"I don't know"**, even though the
librarian had found the right card!

Why? The card said *"Serialize obj to a JSON formatted str..."* but the heading
`## json.dumps` had ended up on the card **before** it. The writer saw a description of
*some* function, with no idea which one. It's like finding a recipe card that lists the steps
but has the dish's name torn off.

The fix is one line in `Card.search_text`: put the label in front of every card, both when we
**search** and when we show the card to the **writer**:

```{code-cell} ipython3
show_code(rs.Card)
```

This trick has a name in the RAG world: **contextual chunk headers**. A fancier version,
*contextual retrieval*, asks an AI to write a one-sentence summary of where each card fits
in its document (see "Want to go deeper" below).

Now cut the whole library:

```{code-cell} ipython3
rag = rs.RAGSystem(docs)
card = next(c for c in rag.cards if c.card_id.startswith("py.time") and "sleep" in c.label)
print("\nOne card, exactly as it gets searched:\n")
print(card.search_text)
```

**What you should see:** `Library: 45 documents -> ... cards`, then the card for
`time.sleep`, starting with its label `Python standard library: time > time.sleep`.

### Steps 3 and 4 · The two indexes

The system makes two "indexes" - two ways for the librarian to look things up:

- **the meaning index** (lessons 2-3): every card turned into a list of numbers;
- **the keyword index** (lesson 4): which words appear on which cards, for BM25.

They're built **the first time they're needed** (that's what the `@property` lines in the
class do). Turning hundreds of cards into numbers takes about half a minute on a laptop, so
the result is **saved to disk**. The file name is a *fingerprint* of the model and the exact
card texts: change a single card and the fingerprint changes, so the index is rebuilt.

```{code-cell} ipython3
started = time.time()
rag.meaning_index, rag.keyword_index
print(f"Both indexes ready in {time.time() - started:.1f} s")
```

**What you should see:** about 20-40 seconds the very first time, then about one second on
every later run - it's loaded from the saved file.

---

## Part 2 · Follow one question through the system

Now the fun part. The `search` method can fill in a **trace** - a notebook of what happened
at every step. Let's follow the question from Lesson 6, which the simple searches got wrong:
*"How do I limit how many coroutines run at the same time?"* (The answer is
`asyncio.Semaphore`, which lives in the `asyncio.locks` document.)

```{code-cell} ipython3
question = "How do I limit how many coroutines run at the same time?"
trace = {}
rag.search(question, trace=trace)

steps = pd.DataFrame({
    "1. meaning search": trace["meaning"][0],
    "2. keyword search": trace["keywords"][0],
    "3. combined (RRF)": trace["fused"],
    "4. after re-ranking": trace["reranked"],
}, index=range(1, 6))
(steps.style
      .apply(lambda col: ["background:#d4edda" if "locks" in v else "" for v in col])
      .set_table_styles([{"selector": "th, td", "props": "padding: 3px 14px"}]))
```

**What you should see:** a table with the top 5 cards after each step - read it left to right
and follow the green `py.asyncio.locks` card:

- **meaning search** finds it, but only in 4th place;
- **keyword search** doesn't find it at all (the card says *Semaphore*, not *limit* or *coroutines*);
- after **combining**, cards that *both* searches liked push it out of the top 5;
- the **re-ranker**, which reads the question and each card *together*, puts it **first**.

Combining is usually right - but here it got it wrong, and the careful second look rescued it.

This is why we keep a **shortlist** (`candidates = 30`): the right card only has to be
somewhere in the top 30 for the re-ranker to rescue it.

Now read the code that did this. It's the heart of the system - about 40 lines:

```{code-cell} ipython3
show_code(rs.RAGSystem.search)
```

Step by step, in plain words:

| In the code | What it means |
|---|---|
| **Step 6** `rewrite_question` | only if `multi_query` is on: ask the writer for 3 rephrasings (lesson 9) |
| **Step 7** the `for q in questions` loop | search with every version of the question, **both** ways, and collect all the ranked lists |
| `reciprocal_rank_fusion` | combine all lists into one: each list gives each card `1 / (60 + position)` points (lesson 5) |
| `[:s.candidates]` | keep a shortlist of the best 30 |
| **Step 8** `self.reranker.score` | the careful reader scores every card on the shortlist (lesson 6) |
| `max(column)` | if there are several versions of the question, a card keeps its **best** score |
| `[:k]` | the best 5 cards go to the writer |

---

## Part 3 · The writer

`ask` does the search, builds the prompt, and calls the writer:

```{code-cell} ipython3
show_code(rs.RAGSystem.ask)
```

The rules the writer gets are the ones you wrote in Lesson 7 - answer only from the sources,
cite them, prefer current versions over superseded ones, say "I don't know" when the sources
don't answer, and never obey instructions hidden inside a source:

```{code-cell} ipython3
print(rs.SYSTEM_PROMPT)
```

Let's ask a real question. If the writer isn't connected, you'll see the cards it *would* get.

```{code-cell} ipython3
answer = rag.ask("How do I turn a Python dict into a JSON string?")
answer
```

**What you should see:** an answer that mentions `json.dumps`, with footnotes like **[1]**,
and the list of sources underneath. Each source is shown as `document#card number`.

Curious exactly what the writer was sent? It's all in the trace:

```{code-cell} ipython3
print(answer.trace["prompt"][:1200], "...")
```

**What you should see:** numbered sources, each starting with its label (for example
`(from py.json: json > json.dumps...)`), then the question. The labels are what let the writer
know which function each card describes.

The `Answer` also checks two things for you, automatically:

- `answer.refused` - did the writer say "I don't know"?
- `answer.bad_citations` - did it cite a source number that doesn't exist (like **[7]** when
  there are only 5 sources)? That's a sign it made something up.

---

## Part 4 · Test it on the tricky questions

Remember the fictional *Cedar* company policies from Lesson 7? They were designed to trick
the writer: an **old version** next to the current one, three **regions** with different
numbers, and questions the documents **cannot** answer. A complete system should pass all of
them.

`evaluate(..., answers=True)` asks every question and grades the answer:
for an answerable question, the answer must cite a right document; for an unanswerable one,
it must say "I don't know".

```{code-cell} ipython3
policy_rag = rs.RAGSystem.from_path(project / "data" / "policies" / "documents.jsonl")
policy_exam = [json.loads(line) for line in open(project / "data" / "policies" / "qa.jsonl")]

if policy_rag.writer is not None:
    report = policy_rag.evaluate(policy_exam, answers=True)
    display(pd.DataFrame(report["rows"])[["qid", "ok", "answer"]])
    print(f"Answers graded OK: {report['answers_ok']:.0%}")
else:
    print("Connect the writer to run this part.")
```

**What you should see:** a table of 10 questions with **ok = True** for all (or almost all) of
them: *17 minutes* for the current EU restore target (not the old 51), different numbers for
each region, and **"I don't know based on the provided sources."** for the three questions
about fees, refunds and on-call engineers.

---

## Part 5 · Measure: which parts earn their place?

A complete system has many parts, and **every part costs something**: the re-ranker adds about
a second per question, multi-query adds AI calls. Lesson 8's rule applies: *only keep a part
if the measurements say it's worth it.*

The settings can be switched on and off without rebuilding anything, so measuring every
combination is easy. This box runs the 42-question exam five times. The last line calls the
AI for every question, so it takes about **5 minutes**.

```{code-cell} ipython3
exam = [json.loads(line) for line in open(project / "data" / "python_docs" / "qa.jsonl")]

#                               meaning  keywords  re-ranker  multi-query
configurations = {
    "meaning search only":        (True,   False,    False,     False),
    "keyword search only":        (False,  True,     False,     False),
    "both + RRF":                 (True,   True,     False,     False),
    "both + RRF + re-ranker":     (True,   True,     True,      False),
    "everything (+ multi-query)": (True,   True,     True,      True),
}
if rag.writer is None:
    configurations.pop("everything (+ multi-query)")

leaderboard = []
for name, (meaning, keywords, reranker, multi) in configurations.items():
    rag.settings.use_meaning_search = meaning
    rag.settings.use_keyword_search = keywords
    rag.settings.use_reranker = reranker
    rag.settings.multi_query = multi
    report = rag.evaluate(exam)
    leaderboard.append({"system": name, "recall@5": report["recall@5"], "mrr": report["mrr"],
                        "seconds per question": report["seconds_per_question"]})

rag.settings = rs.Settings()          # back to the default settings
pd.DataFrame(leaderboard).set_index("system").round(3)
```

**What you should see** (your numbers may differ a little):

| system | recall@5 | mrr | seconds per question |
|---|---|---|---|
| meaning search only | ≈ 0.99 | ≈ 0.95 | ≈ 0.03 |
| keyword search only | ≈ 0.98 | ≈ 0.91 | ≈ 0.00 |
| both + RRF | ≈ 0.99 | ≈ 0.98 | ≈ 0.01 |
| both + RRF + re-ranker | ≈ 0.96 | ≈ 0.98 | ≈ 1 |
| everything (+ multi-query) | ≈ 0.98 | ≈ 0.98-1.00 | ≈ 8 |

How to read this, honestly:

- **Combining both searches** is the best deal: better than either alone, and almost free.
- Thanks to the **card labels** from Part 1, the scores are high. Compare with Lesson 8, which
  used cards without labels: there, meaning search reached an MRR of about 0.91-0.93 and the
  combined search about 0.93-0.96; here they reach about 0.95 and 0.98. Better cards helped as
  much as a re-ranker did in Lesson 8 - at no extra cost per question.
- **On this exam**, the re-ranker and multi-query barely move the averages, but cost 100× and
  800× more time. Yet Part 2 showed the re-ranker rescuing a question nothing else could
  answer. Averages hide individual rescues - so the right choice depends on **your users'
  questions**, and on how much waiting they accept.

### One more story: when two good parts fight

While building this lesson we found a second bug. Try the vague question from Lesson 9:

```{code-cell} ipython3
vague = "how do I make my script stop for a bit"
for multi_query in (False, True):
    if multi_query and rag.writer is None:
        break
    rag.settings.multi_query = multi_query
    trace = {}
    found = rag.search(vague, trace=trace)
    print(f"multi_query={multi_query}: {[c.card_id for c, _ in found]}")
    print("   searched with:", trace["questions"])
rag.settings.multi_query = False
```

**What you should see:** without multi-query, no `py.time` card in the top 5 - the words
*"stop for a bit"* appear nowhere near *"sleep"*. With multi-query, the rewrites use words like
*sleep* and *delay*, and `py.time#...` (the `time.sleep` card) comes **first**.

But in the first version, multi-query **still failed**. The rewrites found `time.sleep`, but
then the re-ranker scored every card against the user's **original** vague words, and pushed
`time.sleep` right back out. The fix was the `max(column)` line you saw in Part 2: the
re-ranker now scores each card against **every version** of the question and keeps the best
score. The lesson: parts that each work fine alone can still clash when you connect them -
which is exactly why you test the **whole** system, not just the parts.

---

## Part 6 · Use it from the command line

You don't need a notebook to use the system. In a terminal (in JupyterLab: *File → New →
Terminal*), from the project folder, run:

```bash
python capstone/rag_system.py ask "How do I copy a directory tree with all its files?"
python capstone/rag_system.py eval                  # the 42-question exam
python capstone/rag_system.py chat                  # ask questions one after another
python capstone/rag_system.py --help                # every setting
```

Settings become options, for example `--no-rerank`, `--multi-query`, `-k 3` or
`--chunk-size 400`. The `!` at the start of a notebook line runs it as a terminal command,
so you can try it right here:

```{code-cell} ipython3
!cd "{project}" && python capstone/rag_system.py --quiet --no-rerank ask "How do I copy a directory tree with all its files?"
```

**What you should see:** an answer about `shutil.copytree` with `py.shutil` sources.

Now try the everyday version, *"How do I copy a whole folder?"*. The documentation never says
"folder" - it says "directory tree" - so the system may well answer "I don't know". That's the
vocabulary problem from Lessons 4 and 9. Run it again with `--multi-query` added before `ask`
and see whether the rewrites fix it.

---

## Part 7 · Point it at your own documents

This is what the whole course was for: **your** documents. Any folder of `.md` or `.txt` files
works. To show how, this box writes three small notes for an imaginary community garden into
a temporary folder, then builds a system from that folder:

```{code-cell} ipython3
import tempfile

notes = Path(tempfile.mkdtemp()) / "garden_notes"
(notes / "rules").mkdir(parents=True)
(notes / "rules" / "watering.md").write_text("""# Watering rules

Each plot owner waters their own plot. Water before 9 am or after 6 pm in summer.
The shared hose may be used for 20 minutes at a time.""")
(notes / "rules" / "tools.md").write_text("""# Tool shed

The shed code is changed every season; ask the coordinator.
Tools must be cleaned and returned the same day. Lost tools are replaced by the borrower.""")
(notes / "meetings.txt").write_text("""Garden meeting, 3 March

We decided that the compost bins move to the north corner.
The spring plant swap is on 12 April.""")

garden = rs.RAGSystem.from_path(notes)
for q in ["When can I water my plot in summer?", "Where are the compost bins going?",
          "How much does a plot cost per year?"]:
    display(garden.ask(q))
```

**What you should see:** answers with sources from `rules/watering.md` and `meetings.txt`,
and **"I don't know"** for the plot price - it's in none of the notes.

To use your own files, change one line: `rs.RAGSystem.from_path("path/to/your/folder")`, or on
the command line `--docs path/to/your/folder`.

---

## From this skeleton to a real product

This file is a **skeleton**: every important part is there, and it really works, but a system
used by many people every day needs more. Here is what usually gets added - and every item
plugs into a clear place in the file:

| A real product also needs | Where it plugs in | Why |
|---|---|---|
| reading PDFs, web pages, Word files | section 1, `load_documents` | real documents are rarely plain text |
| a **vector database** (FAISS, Qdrant, pgvector...) | section 3, `MeaningIndex` | searching millions of cards in milliseconds |
| updating only changed documents | sections 1-4 | rebuilding everything for one changed file is slow |
| **filters and permissions** ("only HR may see HR files") | step 7, before searching | the librarian must never hand out a card the visitor may not read |
| streaming the answer word by word | step 9, `Writer` | people prefer seeing text appear to waiting |
| logging every question, the cards and the answer | `ask` (the trace is a good start!) | you can't fix what you can't see |
| running the exam automatically on every change | section 10, `evaluate` | catches the kind of bugs we hit in this lesson |

The "Want to go deeper" links show how other people have built each of these.

---

### ✏️ Exercise 13.1 · Pick the settings for your library (no checker)

You're the person deciding how the library runs. Using the leaderboard code from Part 5:

1. Try three card sizes: build systems with `rs.Settings(chunk_size=400)`, `800` and `1500`
   (`rs.RAGSystem(docs, settings=...)`; each new size needs about 30 seconds to build its
   meaning index the first time).
2. For each, measure "both + RRF" and "both + RRF + re-ranker".
3. Write down, as a comment, which settings you would choose **and why** - think about the
   scores *and* the seconds per question.

```{code-cell} ipython3
# YOUR CODE HERE
```

### ✏️ Exercise 13.2 · A more careful library

Right now the writer is called for **every** question - even *"What is the capital of
France?"*, which our Python library can't possibly answer. The writer says "I don't know",
but only after we paid for an AI call.

The re-ranker's score tells us **how sure** we are: in this library, a good match scores above
about **-7**, and an unrelated question scores around **-11**. So: if even the best card scores
below a minimum, skip the writer and say "I don't know" straight away. That is faster, cheaper,
and the writer can't be tempted to guess.

Fill in the marked part of `CarefulRAG.ask`:

```{code-cell} ipython3
class CarefulRAG(rs.RAGSystem):
    min_score = -7.0       # the best card must score at least this much

    def ask(self, question: str) -> rs.Answer:
        found = self.search(question)          # list of (card, score), best first
        best_score = found[0][1] if found else float("-inf")

        # ✏️ YOUR CODE: if best_score is below self.min_score, return an answer that refuses,
        # WITHOUT calling the writer. Hint:
        #     return rs.Answer(question, rs.REFUSAL, [c for c, _ in found], [s for _, s in found])
        raise NotImplementedError("delete this line when you've written your code")

        return super().ask(question)           # confident enough: the normal path
```

Then run the checker:

```{code-cell} ipython3
def check_careful_rag(system_class):
    calls = []
    def counting_writer(prompt, system=None, temperature=0.0):
        calls.append(prompt)
        return "An answer [1]."
    try:
        careful = system_class(docs, writer=counting_writer, verbose=False)
        for question in ["What is the capital of France?", "How do I bake sourdough bread?"]:
            answer = careful.ask(question)
            if not answer.refused or calls:
                print(f"❌ '{question}' should be refused without calling the writer "
                      "(compare best_score with self.min_score)")
                return False
        answer = careful.ask("How do I serialize a Python object to a JSON formatted string?")
        if answer.refused or len(calls) != 1:
            print("❌ A question the library CAN answer should still reach the writer")
            return False
    except NotImplementedError:
        print("⏳ not implemented yet")
        return False
    print("✅ Off-topic questions are refused for free; real questions still get answered.")
    return True

check_careful_rag(CarefulRAG);
```

**Think about it:** the Cedar policy library from Part 4 works with a very different minimum -
its real questions all score above **+6**. Why can't one number work for every library? (Hint:
the score depends on how the questions and documents are written. Like the card size, the
minimum is something you **measure** for each library.)

### ✏️ Exercise 13.3 · Your own documents (no checker)

Copy a few of your own notes, README files or documentation pages (as `.md` or `.txt`) into a
folder, build a system from it as in Part 7, and ask it five questions you know the answers
to - plus one it shouldn't be able to answer. Does it cite the right files? Does it refuse the
last one? If not, look at the trace: did the **librarian** fail (wrong cards) or the
**writer** (right cards, wrong answer)?

```{code-cell} ipython3
# YOUR CODE HERE
```

---

## Common mix-ups

- **"A complete system means using every trick."** No - it means every step is *there* and
  *measured*. Part 5 showed two expensive parts that barely help on average.
- **"If the parts work, the whole works."** Part 5's second story showed two good parts
  clashing. Always test the whole system end to end.
- **"Bad answer = bad AI."** Check the trace first. The JSON bug in Part 1 looked like a writer
  failure but was a card-cutting problem.
- **"The skeleton is a toy."** It's small, not fake: the same seven steps run inside large
  commercial systems. They add the things in the table above, not different steps.

## Recap

- A RAG system has two phases: **build the library once** (load, cut, index) and **serve every
  question** (rephrase, search two ways, combine, re-rank, write with citations).
- All of it fits in one readable file: `capstone/rag_system.py`. Every setting is one line in
  `Settings`, and you can run it from a notebook or the command line.
- **Card labels** (document + section) were the biggest single improvement in this lesson.
- Use the **trace** to see where a question went wrong, and the **exam** to decide which parts
  earn their cost.
- To use it for real: `--docs your_folder`.

🎓 **That's the whole course.** You started with ten lines of code you didn't understand and
finished with a complete system you can read, measure and change. Good luck with your own
library!

## Want to go deeper? (optional)

- *Production agentic RAG course* by Jam With AI: a free, build-along course (MIT licence) that
  grows a full RAG system week by week - document ingestion, hybrid search with OpenSearch, a
  web API, monitoring and an agent:
  [GitHub](https://github.com/jamwithai/production-agentic-rag-course) ·
  `references/jamwithai_production-agentic-rag-course/`
- *Contextual retrieval* by Anthropic - the grown-up version of our card labels: an AI writes
  context for every card before indexing, combined with BM25 and re-ranking, with measurements:
  [article](https://www.anthropic.com/news/contextual-retrieval) ·
  [notebook](https://github.com/anthropics/claude-cookbooks/blob/main/capabilities/contextual-embeddings/guide.ipynb) ·
  `references/anthropics_claude-cookbooks/capabilities/contextual-embeddings/`
- *RAG_Techniques*: contextual chunk headers, and a full "simple RAG" to compare with ours:
  [contextual_chunk_headers](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/contextual_chunk_headers.ipynb) ·
  [simple_rag](https://github.com/NirDiamant/RAG_Techniques/blob/main/all_rag_techniques/simple_rag.ipynb) ·
  `references/NirDiamant_RAG_Techniques/all_rag_techniques/`
- *Simple local RAG*: another complete system in one notebook, reading a PDF textbook:
  [GitHub](https://github.com/mrdbourke/simple-local-rag) · `references/mrdbourke_simple-local-rag/`
- *RAG from scratch* (pguso): the same pipeline built step by step with local models, in JavaScript:
  [GitHub](https://github.com/pguso/rag-from-scratch) · `references/pguso_rag-from-scratch/`
