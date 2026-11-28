# FTEC5660 Homework 4 — retrieval for a RAG assistant over company reports

## Homework 4 solution

### The pipeline

```
40 HTML documents
      │  chunk_document()                         (no LLM, Task 1.2)
      ▼
┌─ metadata from the first lines: company, fiscal_year, doc_type ─┐
│  walk the body in order; <table> → table_to_text()  (Task 1.1)  │
│  merge blocks into chunks ≤ 1500 chars, header =                │
│  [company | doc_type | FYxxxx | section: ...]                   │
└──────────────┬──────────────────────────────────────────────────┘
               ▼  317 chunks
        build_index()                                (no LLM, Task 2)
               │  BM25Okapi over the chunk text, tokens keep
               │  commas/decimals in numbers; chunks grouped by company
               ▼
        parse_query()  (LLM + regex, Task 2.2)
               │  year = regex 20xx (also catches "FY2024")
               │  companies + doc_type = deepseek-v4-flash, given the
               │  corpus company list; rule-based fallback
               ▼
        retrieve()                                     (Task 2 + 3)
   1. candidates = chunks of the questioned companies
      (substring-safe company keys strip "Inc."/"Ltd.")
   2. keep only the doc_type; for annual reports only
      fiscal_year ∈ {year, year+1}   (FY2024 figures also sit in the
      prior-year column of the FY2025 report)
   3. rank by BM25 + "fact-position" bonus: +3 per question content
      word found at the start of a line or right after a "|" / ":"
      ("Gross profit | 2025: … | 2024: 1,805.4",
       "William Lambert | Title: Chief Financial Officer")
   4. comparison (≥2 companies): one fact chunk per company, in
      reverse question order (the fixed generator compares more
      reliably in that order — measured, see the ablation)
   5. abstention: if filtering left nothing → [] (unknown company,
      uncovered year). Otherwise ask the LLM to extract the answer
      from the selected chunks; if it says NOT_FOUND → []
               ▼
     ≤ 5 chunks → the fixed generator → answer / NOT_FOUND
```

In words: parsing is BeautifulSoup-only. `table_to_text` prints one line per
table row as `row label | column header: value`, with the caption (the unit)
on the first line, so every number keeps its row and its column. Chunking
reads company / fiscal year / doc type from the first lines of each document,
then walks the body in document order, renders tables with `table_to_text`,
and greedily merges blocks into chunks of at most 1500 characters. Every
chunk starts with a small header holding the metadata and the section titles
it covers, which gives BM25 something to anchor on and gives the generator a
clear provenance label.

Retrieval is lexical only, as required. The index is `rank_bm25`'s BM25Okapi
with a tokenizer that keeps the commas and decimals inside numbers, plus a
plain inverted list from company key to chunk ids. The question is parsed
into companies / fiscal year / doc type: the year is a regular expression
(the obvious `\b(20\d{2})\b` misses "FY2024" — there is no word boundary
between `Y` and `2` — so the regex uses a look-behind instead), and the
companies and document type come from one short LLM call that is given the
list of companies seen while chunking, with a rule-based fallback so a failed
call never breaks the run.

Candidates are filtered on metadata first, because BM25 cannot tell
"Northgate Robotics" from "Northgate Payments" or 2024 from 2025. Ranking is
BM25 plus a bonus for question words that appear in "fact positions" — the
start of a line or right after a `|` or `:` — because that is where numbers
and names actually live in these documents. Narrative chunks (letters,
MD&A) mention every keyword but state no exact figure; the bonus is what
moves the chunk that states the figure above the chunks that merely talk
about it. Ranking also mildly prefers the asked year's own report, so both
comparison chunks lead with the asked year as their first column. For
comparisons I return exactly one fact chunk per company:
extra chunks only give the fixed generator room to miscompare, and listing
the companies in reverse question order measurably improved its comparisons
(10/12 → 12/12 in a controlled A/B).

Abstention is two-layered. Rules handle the structural cases: a questioned
company that matches no corpus company, or a fiscal year the corpus does not
cover, leaves an empty candidate set, and the retriever returns `[]`. The
remaining case — a company and year that exist, but a figure that is never
disclosed (lobbying expenses, customer churn) — needs a content check. I
first tried asking the LLM "is the exact fact in this context, YES/NO", and
it was terrible: it answered NO on almost half of the answerable questions
(a false abstain costs kept-points, recall and accuracy at once). The fix is
to ask the question the same way the generator will — extract the answer, or
reply NOT_FOUND — and abstain only on NOT_FOUND. Extraction is a task this
model is good at, and it reduced false abstains from ~40% to 0 on the public
set while still rejecting every unanswerable question.

### Ablation study

Each variant changes exactly one component relative to the row above it, on
the public test set (60 questions, 46 answerable / 14 unanswerable). Run it
yourself with `python ablation.py --data-folder public_test`.

| variant | change | chunks | recall@5 | accuracy | kept | rejected |
|---|---|---|---|---|---|---|
| B0 | naive RAG (Tutorial 7): get_text, RecursiveCharacterTextSplitter, BM25 top-5, no parsing, never [] | 227 | 34.8% | 45.0% | 100% | 0% |
| V1 | + table_to_text | 257 | 30.4% | 45.0% | 100% | 0% |
| V2 | + metadata chunking (sections, header, metadata) | 317 | 45.6% | 53.3% | 100% | 0% |
| V3 | + query-parse filtering (company / doc_type / year) | 317 | 84.8% | 86.7% | 100% | 0% |
| V4 | + fact-aware ranking (line-label bonus, asked-year boost) | 317 | 100% | 96.7% | 100% | 0% |
| V5 | + comparison focus (1 chunk per company, reverse order) | 317 | 100% | 96.7% | 100% | 0% |
| V6 | + rule abstention (empty candidates → []) | 317 | 100% | 100% | 100% | 71.4% |
| V7 | + LLM fact-presence check (== submitted retrieve) | 317 | 100% | 100% | 100% | 100% |

What each step did and why:

* **B0 → V1 (table_to_text): slightly worse recall (34.8% → 30.4%).** Honest
  result: with no metadata filtering, the whole corpus is one candidate pool,
  and the extra table lines dilute the BM25 signal of narrative chunks while
  every company's tables look alike, so the top-5 fills with similar-looking
  statements of the wrong company or year. Table structure is not what the
  naive stage is missing — filtering is. (It still matters later: without
  `table_to_text` the fact chunks would not contain the values in a form the
  scorer and the generator can read, and Task 1.1 would be 0.)
* **V1 → V2 (metadata chunking): +15 points of recall.** Splitting by
  document structure instead of a fixed character window keeps each financial
  statement in one chunk with its caption, adds the section header, and makes
  the metadata available for filtering.
* **V2 → V3 (query-parse filtering): +39 points of recall, the single
  biggest jump.** Ten companies share words like "Northgate" and every report
  mentions both 2024 and 2025; BM25 alone cannot separate them, metadata can.
  Filtering to the questioned companies, the asked document type, and the
  asked year (plus year+1 for annual reports, because the FY2024 figure also
  sits in the prior-year column of the FY2025 report) removes most of the
  look-alike chunks.
* **V3 → V4 (fact-aware ranking): recall 84.8% → 100%.** Inside the right
  documents, narrative chunks (letter, MD&A) still outrank the statement
  chunks that actually print the figure. The +3-per-content-word bonus for
  words appearing at the start of a line or right after a `|`/`:` moves the
  fact chunk up exactly where BM25 scores are close (9–35 range), and a +2
  preference for the asked year's own report makes both comparison chunks
  lead with the asked year as their first column.
* **V4 → V5 (comparison focus): same averages, better comparisons.** The
  aggregates do not move (recall is already 100%), but returning exactly one
  fact chunk per company, in reverse question order, fixes the generator's
  miscomparations — in a controlled A/B on the 12 public comparisons the same
  chunks in question order scored 10/12 (plus one malformed answer) and in
  reverse order 12/12. It also keeps the pipeline stable: without it,
  repeated full runs flip one comparison question about half the time.
* **V5 → V6 (rule abstention): rejected 0% → 71.4% at zero cost to kept.**
  Structural unanswerables (company not in corpus, year not covered) already
  leave an empty candidate set, so returning [] there is free accuracy and
  abstention points.
* **V6 → V7 (LLM fact-presence check): rejected 71.4% → 100%.** The four
  remaining unanswerables ask about real companies in covered years but
  undisclosed figures (lobbying, churn, …). The extract-or-NOT_FOUND check
  catches all of them without a single false abstain.

(One caveat on the last row: temperature 0 is not perfectly deterministic.
Across repeated full runs of the identical V7 code, accuracy is 100% most of
the time and 98.3% occasionally, with exactly one comparison question
flipping. The retrieval side — recall, kept, rejected — is stable at 100%.)

### Error analysis

Three findings from watching `results.csv` while iterating:

1. **The YES/NO answerability check was the single worst component.** With
   "reply YES if the exact fact is in the context", the model said NO on
   19 of 46 answerable questions — it treated "the fact is not in the top-3
   chunks I was shown" as "the fact does not exist". Switching to
   extract-the-answer-or-NOT_FOUND (the same contract as the generator)
   removed all false abstains while still rejecting the four undisclosed
   figures. Lesson: ask an LLM to do the task it is good at, not to judge
   existence.
2. **Narrative chunks outrank fact chunks under plain BM25.** For "gross
   profit FY2024", the letter to shareholders and the MD&A repeat every
   content word and rank above the income-statement chunk that actually
   prints "Gross profit | 2024: 1,805.4" (it sat at rank 8). BM25 scores in
   this corpus span 9–35, so a small, targeted bonus (+3 per content word
   in a fact position) is enough to flip the order exactly where needed.
   When I first allowed the bonus to accumulate per line instead of per
   word, balance-sheet chunks got +87 and the ranking collapsed — the bonus
   must stay small and capped.
3. **The fixed generator compares numbers erratically depending on chunk
    order.** In a controlled A/B on the 12 public comparisons, the same two
    fact chunks in question order gave 10/12 correct (plus one malformed
    answer), and in reverse question order 12/12. There is no deep reason
    visible in the prompt; it is simply a quirk of a small model reading
    "[1] … [2] …" contexts. Since retrieve() controls the order, it lists
    the comparison chunks in reverse question order. A seemingly more
    principled rule — parse both values from the chunks and put the smaller
    figure first — scored worse in a full run (it flipped q023 the other
    way), so the report keeps the empirical rule.

## Task 6 Reflection

### What kind of person would I want to be in that world?

Honestly, the same kind I want to be now - someone my friends call when something
goes wrong, not when something needs automating. If AI takes over producing, the
scarce thing becomes caring about the result. I want to be the person who still
goes to check the warehouse himself, the way Philip Fisher's scuttlebutt method
says: don't trust the report, go and ask the customer.

### Which of your current ambitions would still matter?

The ones about people. "Build something people rely on" survives - the tool
changes, the relying doesn't. Pure output-based ambitions, like "write more code
than everyone", will look the way "be the fastest at mental arithmetic" looks now.

### What do you want to be known for beyond productivity?

Being the one who noticed. Anyone can generate twenty investment theses in a
minute; almost nobody reads the footnotes and finds the one number that doesn't
add up. In this homework the generator was fixed for everyone - the only
difference between a good answer and a wrong one was whether the retriever had
done the boring checking work. I want a reputation for that boring checking work.

### What are you willing to struggle for, even when AI could make the struggle unnecessary?

Understanding things from first principles. It is tempting to let the agent fetch,
summarize and conclude - I felt that pull doing HW2 and HW3, where the models
could produce a plausible answer to almost anything. But every time I actually
traced a number back to the document myself, I caught something the smooth answer
had glossed over. The struggle is the training; skipping it means arriving at the
destination with no legs.

### What skills, qualities, or experiences would still make you valuable?

Judgement about when the machine is wrong, and the nerve to act on it. Taste,
maybe. Also the unglamorous stuff from this course: knowing how to split a messy
HTML report into chunks a system can actually search, and knowing that a YES/NO
question to an LLM is a completely different animal from an extract-the-answer
question. The tooling will change, but the habit of measuring instead of guessing
won't expire.

### If your value is no longer determined primarily by what you can do, how will you define who you are?

By what I choose to pay attention to and what I refuse to hand over. Doing things
is about to be cheap; deciding what is worth doing and standing behind the outcome
isn't.

### What should you start doing differently tomorrow?

Verify one thing a day the slow way before accepting the fast answer. In this
homework that habit literally paid marks: every point I lost along the way came
from trusting a smooth answer I hadn't checked, and every point I gained came
from looking at the actual chunks. Small habit, real money.

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw4.py --data-folder public_test   # writes results.csv
python3 ablation.py --data-folder public_test  # Task 5 table
```
