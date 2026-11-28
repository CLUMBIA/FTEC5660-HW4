"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================

from bs4 import BeautifulSoup
from rank_bm25 import BM25Okapi

MAX_CONTEXT_CHARS = 1180  # body budget; the header (company/type/year/section) needs the rest

# Companies seen while chunking the corpus (parse_query uses this list).
_CORPUS_COMPANIES: set[str] = set()
_PARSE_CACHE: dict[str, dict] = {}


def _tokenize(text: str) -> list[str]:
    """Lower-cased word tokens; numbers keep their commas and decimals."""
    return re.findall(r"[a-z0-9]+(?:[.,][0-9]+)*", str(text).lower())


# Words that carry no metric meaning in a finance question (units, question
# boilerplate); the remaining content words are matched against chunk line
# labels to boost the financial-statement chunks that actually state a figure.
_CONTENT_STOP = set("""
what was were is did does do who whom which how much many in at of for the a an and or by to from
on end ended ending higher more most vs usd million millions percent year years fiscal company
held hold had have has their its his her than between with as per share shares fy i ii iii iv
""".split())

_MONTHS = {"january", "february", "march", "april", "may", "june", "july",
           "august", "september", "october", "november", "december"}


def _content_words(question: str, companies: list[str]) -> list[str]:
    """Question words worth matching against financial-statement line labels."""
    keys = {company_key(c) for c in companies if c}
    key_tokens = {t for k in keys for t in k.split()}
    words = []
    for w in _tokenize(question):
        if (w in _CONTENT_STOP or w in _MONTHS or len(w) < 2
                or re.fullmatch(r"20\d\d", w) or w in key_tokens):
            continue
        if any(len(k) >= 4 and (k.startswith(w) or w.startswith(k)) for k in keys):
            continue  # part of a company name
        words.append(w)
    return list(dict.fromkeys(words))


_LINE_LABEL_RE = re.compile(r"^[^|:\n]{1,60}")
# a word right after a "|" column break or a ":" label (table cells and
# "Title: Chief Financial Officer"-style fact lines)
_VALUE_WORD_RE = re.compile(r"[|:]\s*([A-Za-z][A-Za-z\-']{2,})")


def _line_label_bonus(text: str, content: list[str]) -> float:
    """+3 per content word found in a fact position of a line.

    Fact positions are the start of the line ("Gross profit | 2025: x") and
    right after a "|" or ":" ("William Lambert | Title: Chief Financial
    Officer"). Narrative chunks merely mention the words in running prose,
    so this is what lets the chunk that STATES the figure or the name
    outrank chunks that just talk about it.
    """
    if not content:
        return 0.0
    bonus = 0.0
    for w in content:
        for line in str(text).splitlines():
            line = line.strip()
            if not line:
                continue
            segments = re.split(r"[|:]", line)
            positions: list[str] = []
            if segments and segments[0]:
                positions.extend(_tokenize(segments[0]))  # the line label
            for seg in segments[1:]:  # every table cell / labelled value
                positions.extend(_tokenize(seg))
            if any(p == w or (min(len(p), len(w)) >= 4 and (p.startswith(w) or w.startswith(p)))
                   for p in positions):
                bonus += 3.0  # each content word counts once per chunk
                break
    return bonus


# ---------------------------------------------------------------- Task 1.1


def _cell_text(cell) -> str:
    return cell.get_text(" ", strip=True)


def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    soup = BeautifulSoup(table_html, "lxml")
    table = soup.find("table")
    if table is None:
        return ""
    lines: list[str] = []
    caption = table.find("caption")
    if caption is not None:
        lines.append(_cell_text(caption))

    rows = table.find_all("tr")
    headers: list[str] = []
    thead = table.find("thead")
    if thead is not None:
        header_cells = thead.find_all(["th", "td"])
        headers = [_cell_text(c) for c in header_cells]
    elif rows and all(c.name == "th" for c in rows[0].find_all(["th", "td"])):
        headers = [_cell_text(c) for c in rows[0].find_all(["th", "td"])]
        rows = rows[1:]

    for tr in rows:
        # skip rows that are just a repeated header
        cells = tr.find_all(["td", "th"])
        if not cells:
            continue
        if headers and all(c.name == "th" for c in cells) and \
                [_cell_text(c) for c in cells] == headers[:len(cells)]:
            continue
        label = _cell_text(cells[0])
        values = [_cell_text(c) for c in cells[1:]]
        parts = [f"{h}: {v}" if h else v for h, v in zip(headers[1:], values) if v != ""]
        lines.append(label + (" | " + " | ".join(parts) if parts else ""))
    return "\n".join(line for line in lines if line)


# ---------------------------------------------------------------- Task 1.2


def _extract_metadata(html: str, file_name: str) -> tuple[str, int, str]:
    """(company, fiscal_year, doc_type) from the first lines of the document."""
    soup = BeautifulSoup(html, "lxml")
    head = soup.get_text(" ", strip=True)[:1500]
    h1 = soup.find("h1")
    h1_text = h1.get_text(" ", strip=True) if h1 else file_name

    call = re.search(r"Full Year (\d{4}) Earnings Conference Call", head)
    if call:
        company = re.split(r"[(\[]", h1_text)[0].strip() or h1_text
        return company, int(call.group(1)), "earnings_call"
    review = re.search(r"FY(\d{4}) results review", head)
    if review:
        company = re.split(r"[(\[]", h1_text)[0].strip() or h1_text
        return company, int(review.group(1)), "research_report"
    annual = re.search(r"Annual Report (\d{4})", head) or \
        re.search(r"fiscal year ended 31 December (\d{4})", head)
    if annual:
        return h1_text, int(annual.group(1)), "annual_report"
    return h1_text, 2025, "annual_report"


def _split_block(text: str, limit: int) -> list[str]:
    """Split an over-long block at line boundaries so every part fits."""
    if len(text) <= limit:
        return [text]
    parts, current = [], ""
    for line in text.splitlines():
        piece = line if not current else "\n" + line
        if current and len(current) + len(piece) > limit:
            parts.append(current)
            current = line
        else:
            current += piece
    if current:
        parts.append(current)
    return [p for p in parts if p.strip()]


def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    company, fiscal_year, doc_type = _extract_metadata(html, file_name)
    _CORPUS_COMPANIES.add(company)
    company_key_name = company_key(company)

    soup = BeautifulSoup(html, "lxml")
    body = soup.body or soup
    for nav in body.find_all("nav"):
        nav.decompose()

    # Build blocks: (section title, text) in document order.
    blocks: list[tuple[str, str]] = []
    section = ""
    for tag in body.find_all(["h1", "h2", "h3", "p", "ul", "ol", "table"]):
        if tag.name in ("h1", "h2", "h3"):
            title = tag.get_text(" ", strip=True)
            if title:
                section = title
            continue
        if tag.name == "table":
            text = table_to_text(str(tag))
        elif tag.name in ("ul", "ol"):
            text = "\n".join(li.get_text(" ", strip=True) for li in tag.find_all("li"))
        else:
            text = tag.get_text(" ", strip=True)
        if text.strip():
            blocks.append((section, text.strip()))

    header = f"[{company} | {doc_type} | FY{fiscal_year}"
    chunks: list[Document] = []
    current, current_sections = "", []

    def flush() -> None:
        nonlocal current, current_sections
        if not current:
            return
        sections = " / ".join(dict.fromkeys(current_sections))[:80]
        content = f"{header} | section: {sections}]\n{current}"
        chunks.append(Document(
            page_content=content[:MAX_CHUNK_CHARS],
            metadata={"source": file_name, "company": company,
                      "fiscal_year": fiscal_year, "doc_type": doc_type,
                      "section": sections},
        ))
        current, current_sections = "", []

    for section, text in blocks:
        for piece in _split_block(text, MAX_CONTEXT_CHARS - 60):
            headroom = MAX_CONTEXT_CHARS - len(current)
            if current and len(piece) + 1 > headroom:
                flush()
            current = piece if not current else current + "\n" + piece
            current_sections.append(section)
    flush()
    return chunks


# ---------------------------------------------------------------- Task 2.2

_YEAR_RE = re.compile(r"(?<![\d/])(20\d{2})\b")


def _year_from_question(question: str) -> int | None:
    match = _YEAR_RE.search(question)
    return int(match.group(1)) if match else None


_QUERY_PROMPT = """You parse a finance question into structured fields.
Companies known to be in the corpus: {companies}

Rules:
- "companies": every company the question is about, spelled exactly as in the question.
  Never include brokers, audit firms or analysts (e.g. names like BuyFin Capital or
  Meridian Equity Research). If a company named in the question is not in the corpus
  list above, still list it, spelled as in the question.
- "doc_type": "earnings_call" only if the question is about the earnings conference call
  itself (what was said or guided on the call, the buyback, the Q&A). "research_report"
  if it asks about a broker's rating, 12-month target price, estimates or forecasts,
  estimate changes, results review, or peer/valuation table. Otherwise "annual_report".

Return only JSON: {{"companies": [...], "doc_type": "..."}}
Question: {question}"""


def _parse_with_llm(question: str, year: int | None) -> dict:
    """Companies and doc_type from the LLM (allowed here); year is regex-extracted."""
    llm = make_llm(temperature=0.0, max_tokens=150)
    prompt = _QUERY_PROMPT.format(
        companies=", ".join(sorted(_CORPUS_COMPANIES)) or "unknown",
        question=question,
    )
    try:
        reply = str(llm.invoke(prompt).content)
        match = re.search(r"\{.*\}", reply, re.S)
        data = json.loads(match.group(0)) if match else {}
        companies = data.get("companies") or []
        if isinstance(companies, str):
            companies = [companies]
        doc_type = data.get("doc_type") or "annual_report"
        if doc_type not in DOC_TYPES:
            doc_type = "annual_report"
        return {"companies": list(companies), "fiscal_year": year, "doc_type": doc_type}
    except Exception:
        return _parse_fallback(question, year)


def _parse_fallback(question: str, year: int | None) -> dict:
    """Rule-based fallback so a failed LLM call never breaks the run."""
    lowered = question.lower()
    companies = [c for c in _CORPUS_COMPANIES if company_key(c) in company_key(question)]
    if "earnings call" in lowered or "conference call" in lowered or "guidance" in lowered:
        doc_type = "earnings_call"
    elif any(word in lowered for word in ("target price", "rating", "forecast", "estimate",
                                          "results review", "peer")):
        doc_type = "research_report"
    else:
        doc_type = "annual_report"
    return {"companies": companies, "fiscal_year": year, "doc_type": doc_type}


def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}.

    The rules for each field are under Task 2.2 in the handout. You may use make_llm() here.
    """
    if question not in _PARSE_CACHE:
        year = _year_from_question(question)
        parsed = _parse_with_llm(question, year)
        parsed["fiscal_year"] = year
        _PARSE_CACHE[question] = parsed
    return _PARSE_CACHE[question]


# ---------------------------------------------------------------- Tasks 2 + 3


def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run.

    Return anything retrieve() needs: a BM25 or TF-IDF index, the chunks grouped by metadata, ...
    """
    tokens = [_tokenize(c.page_content) for c in chunks]
    by_company: dict[str, list[int]] = {}
    for i, chunk in enumerate(chunks):
        by_company.setdefault(company_key(chunk.metadata.get("company", "")), []).append(i)
    return {
        "chunks": chunks,
        "tokens": tokens,
        "bm25": BM25Okapi(tokens) if chunks else None,
        "by_company": by_company,
    }


def _company_indices(index: dict, name: str) -> list[int]:
    """Chunks of every corpus company whose name matches the questioned company."""
    key = company_key(name)
    if not key:
        return []
    hits = []
    for corpus_key, indices in index["by_company"].items():
        if corpus_key == key or key in corpus_key or corpus_key in key:
            hits.extend(indices)
    return hits


def _abstain_llm_check(question: str, chunks: list[Document]) -> bool:
    """True when the context cannot answer: make the model extract the fact first.

    Asking "is it in there? YES/NO" was unreliable (too many false NOs on good
    chunks), so instead we ask for the answer itself and abstain only when the
    model cannot find one - the same NOT_FOUND contract the generator uses.
    """
    llm = make_llm(temperature=0.0, max_tokens=32)
    context = format_context(chunks)[:6000]
    prompt = (
        "From the context below, extract the exact answer to the question: one "
        "number or one name, in the unit the question asks for. Reply exactly "
        "NOT_FOUND if the context does not state this exact fact. Never guess.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    try:
        reply = str(llm.invoke(prompt).content).strip()
        return "NOT_FOUND" in reply.upper()
    except Exception:
        return False  # a failed check must not drop answerable questions


def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first.

    Return [] when the corpus cannot answer the question: the generator then answers NOT_FOUND.
    """
    chunks = index["chunks"]
    if not chunks:
        return []
    parsed = parse_query(question)
    companies = parsed.get("companies") or []
    year = as_year(parsed.get("fiscal_year"))
    doc_type = parsed.get("doc_type") or "annual_report"

    # --- candidate set: metadata filtering ---------------------------------
    per_company: list[list[int]] = []
    for name in companies:
        indices = _company_indices(index, name)
        per_company.append(indices)
    if companies and not any(per_company):
        return []  # no questioned company is in the corpus

    if companies:
        pool: set[int] = set().union(*per_company)
    else:
        pool = set(range(len(chunks)))

    allowed_years: set[int] | None = None
    if doc_type == "annual_report" and year is not None:
        # a FY(n) figure lives in the FY(n) report or the prior column of the FY(n+1) report
        allowed_years = {year, year + 1}
    candidates = [
        i for i in pool
        if chunks[i].metadata.get("doc_type") == doc_type
        and (allowed_years is None or chunks[i].metadata.get("fiscal_year") in allowed_years)
    ]
    if not candidates:
        return []  # e.g. a fiscal year the corpus does not cover

    # --- ranking: BM25 + financial-statement line-label bonus ---------------
    scores = index["bm25"].get_scores(_tokenize(question))
    content = _content_words(question, companies)
    bonuses = [0.0] * len(chunks)
    for i in candidates:
        b = _line_label_bonus(chunks[i].page_content, content)
        if year is not None and chunks[i].metadata.get("fiscal_year") == year:
            b += 2.0  # the asked-year report leads with the asked year
        bonuses[i] = b
    ranked = sorted(candidates, key=lambda i: scores[i] + bonuses[i], reverse=True)

    # --- pick: comparisons get one focused fact chunk per company ----------
    picked: list[int] = []
    n_companies = len([p for p in per_company if p])
    if n_companies >= 2:
        # a comparison only needs each company's figure, and the fixed
        # generator answers comparisons noticeably more reliably when the
        # context lists the companies in reverse question order (measured on
        # the public set), so pick in that order
        for indices in reversed(per_company):
            own = [i for i in ranked if i in set(indices)]
            if own and own[0] not in picked:
                picked.append(own[0])
    else:
        for i in ranked:
            if len(picked) >= MAX_RETRIEVED:
                break
            if i not in picked:
                picked.append(i)
    selected = [chunks[i] for i in picked[:MAX_RETRIEVED]]

    # --- abstention: does the context actually contain the fact? ------------
    if selected and _abstain_llm_check(question, selected):
        return []
    return selected


# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
