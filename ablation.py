"""Task 5 ablation: how much each design choice of the retrieval pipeline matters.

Runs the same 60 public questions through eight pipeline variants and reports
recall@5 (answerable), end-to-end accuracy, and the abstention behaviour.
Each variant changes exactly one component relative to the row above it.

    .venv/bin/python ablation.py --data-folder public_test

Variants
  B0  naive RAG (Tutorial 7): get_text + RecursiveCharacterTextSplitter,
      required metadata, BM25 top-5 over the whole corpus (whitespace tokens),
      no query parsing, never []
  V1  + table_to_text           (tables keep row/column structure)
  V2  + metadata chunking       (chunk_document: sections, headers, metadata)
  V3  + query-parse filtering   (company / doc_type / fiscal-year candidates)
  V4  + fact-aware ranking      (line-label bonus on top of BM25)
  V5  + comparison focus        (one fact chunk per company, reverse question order)
  V6  + rule abstention         ([] when filtering leaves no candidate)
  V7  full pipeline             (V6 + LLM fact-presence check, == hw4.retrieve)
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import hw4
from hw4 import (
    MAX_RETRIEVED,
    answer_correct,
    as_year,
    build_index,
    chunk_document,
    generate,
    load_corpus,
    load_json,
    parse_query,
    retrieval_hit,
    table_to_text,
    _abstain_llm_check,
    _company_indices,
    _tokenize,
)


def naive_chunks(file_name: str, html: str, render_tables: bool) -> list[Document]:
    """B0/V1: one text blob per document, split at a fixed character budget."""
    from bs4 import BeautifulSoup

    company, fiscal_year, doc_type = hw4._extract_metadata(html, file_name)
    meta = {"source": file_name, "company": company,
            "fiscal_year": fiscal_year, "doc_type": doc_type}
    soup = BeautifulSoup(html, "lxml")
    if render_tables:  # V1 keeps table structure; B0 flattens them like get_text
        for table in soup.find_all("table"):
            table.replace_with(table_to_text(str(table)))
    text = soup.get_text("\n", strip=True)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=hw4.MAX_CHUNK_CHARS, chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""])
    return [Document(page_content=p, metadata=meta)
            for p in splitter.split_text(text) if p.strip()]


def bare_retrieve(index: dict, question: str) -> list[Document]:
    """B0-V2: BM25 top-5 over the whole corpus, whitespace tokens, never []."""
    def ws_tokens(text: str) -> list[str]:
        return str(text).lower().split()

    bm25 = hw4.BM25Okapi([ws_tokens(c.page_content) for c in index["chunks"]])
    scores = bm25.get_scores(ws_tokens(question))
    ranked = sorted(range(len(index["chunks"])), key=lambda i: scores[i], reverse=True)
    return [index["chunks"][i] for i in ranked[:MAX_RETRIEVED]]


def filtered_retrieve(index: dict, question: str, bonus: bool, focus: bool,
                      rule_abstain: bool, llm_abstain: bool) -> list[Document]:
    """V3-V7: retrieve() with the optional stages toggled one at a time."""
    chunks = index["chunks"]
    parsed = parse_query(question)
    companies = parsed.get("companies") or []
    year = as_year(parsed.get("fiscal_year"))
    doc_type = parsed.get("doc_type") or "annual_report"

    per_company = [_company_indices(index, name) for name in companies]
    if companies and not any(per_company):
        if rule_abstain:
            return []
        per_company, companies = [], []  # unknown company: search the corpus
    pool = set().union(*per_company) if companies else set(range(len(chunks)))

    allowed_years = None
    if doc_type == "annual_report" and year is not None:
        allowed_years = {year, year + 1}
    candidates = [i for i in pool
                  if chunks[i].metadata.get("doc_type") == doc_type
                  and (allowed_years is None
                       or chunks[i].metadata.get("fiscal_year") in allowed_years)]
    if not candidates:
        if rule_abstain:
            return []
        # earlier variants relax the filter instead of abstaining
        candidates = [i for i in pool
                      if chunks[i].metadata.get("doc_type") == doc_type] or list(pool)

    scores = index["bm25"].get_scores(_tokenize(question))
    if bonus:
        content = hw4._content_words(question, companies)
        bonuses = {}
        for i in candidates:
            b = hw4._line_label_bonus(chunks[i].page_content, content)
            if year is not None and chunks[i].metadata.get("fiscal_year") == year:
                b += 2.0
            bonuses[i] = b
        ranked = sorted(candidates, key=lambda i: scores[i] + bonuses[i], reverse=True)
    else:
        ranked = sorted(candidates, key=lambda i: scores[i], reverse=True)

    picked: list[int] = []
    n_companies = len([p for p in per_company if p])
    if focus and n_companies >= 2:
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

    if llm_abstain and selected and _abstain_llm_check(question, selected):
        return []
    return selected


RETRIEVERS = {
    "B0": lambda index, q: bare_retrieve(index, q),
    "V1": lambda index, q: bare_retrieve(index, q),
    "V2": lambda index, q: bare_retrieve(index, q),
    "V3": lambda index, q: filtered_retrieve(index, q, bonus=False, focus=False,
                                             rule_abstain=False, llm_abstain=False),
    "V4": lambda index, q: filtered_retrieve(index, q, bonus=True, focus=False,
                                             rule_abstain=False, llm_abstain=False),
    "V5": lambda index, q: filtered_retrieve(index, q, bonus=True, focus=True,
                                             rule_abstain=False, llm_abstain=False),
    "V6": lambda index, q: filtered_retrieve(index, q, bonus=True, focus=True,
                                             rule_abstain=True, llm_abstain=False),
    "V7": hw4.retrieve,  # identical to the submitted retrieve()
}

CHUNKERS = {
    "B0": lambda f, h: naive_chunks(f, h, render_tables=False),
    "V1": lambda f, h: naive_chunks(f, h, render_tables=True),
}
for _mode in ("V2", "V3", "V4", "V5", "V6", "V7"):
    CHUNKERS[_mode] = chunk_document


def evaluate(mode: str, folder: Path) -> dict:
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")

    all_chunks = [c for f, html in corpus.items() for c in CHUNKERS[mode](f, html)
                  if isinstance(c, Document) and len(c.page_content) <= hw4.MAX_CHUNK_CHARS]
    index = build_index(all_chunks)
    retrieve = RETRIEVERS[mode]

    with ThreadPoolExecutor(max_workers=8) as pool:
        retrieved = dict(zip(questions, pool.map(lambda q: retrieve(index, q), questions.values())))
        answers = dict(zip(questions, pool.map(
            lambda qid: generate(questions[qid], retrieved[qid]), questions)))

    answerable = [q for q in questions if ground_truth[q]["evidence"]]
    unanswerable = [q for q in questions if not ground_truth[q]["evidence"]]
    recall = sum(retrieval_hit(retrieved[q], ground_truth[q]) for q in answerable) / len(answerable)
    accuracy = sum(answer_correct(answers[q], ground_truth[q]) for q in questions) / len(questions)
    kept = sum(bool(retrieved[q]) for q in answerable) / len(answerable)
    rejected = sum(not retrieved[q] for q in unanswerable) / len(unanswerable)
    return {"mode": mode, "chunks": len(all_chunks), "recall@5": round(recall, 4),
            "accuracy": round(accuracy, 4), "kept": round(kept, 4),
            "rejected": round(rejected, 4)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-folder", default="public_test")
    args = parser.parse_args()
    folder = Path(args.data_folder)
    results = [evaluate(mode, folder) for mode in RETRIEVERS]
    print(f"{'variant':<8}{'chunks':>8}{'recall@5':>10}{'accuracy':>10}"
          f"{'kept':>8}{'rejected':>10}")
    for r in results:
        print(f"{r['mode']:<8}{r['chunks']:>8}{r['recall@5']:>10.1%}{r['accuracy']:>10.1%}"
              f"{r['kept']:>8.1%}{r['rejected']:>10.1%}")
    out = Path("ablation_results.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
