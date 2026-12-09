# Product Cost Assistant: RAG + Agent

A question-answering assistant over supplier contracts and cost data. I
built it to show how a language model, retrieval, and a database tool
can work together on a real business problem: understanding why a
supplier's cost changed.

All documents and cost data in this project are synthetic — I invented
the suppliers, prices, and events so the project is fully self-contained
and no real company data is involved.

## What it does

Two tools in one place, chosen by a language model:

1. **Ask the documents.** I ask a question about a supplier contract,
   rate sheet, or surcharge. The assistant searches the documents,
   then a local language model (Phi-3-mini) writes the answer using
   only the retrieved passages and cites them. Every answer is
   grounded — I can see exactly which document each claim came from.
2. **Explain a cost variance.** I pick a supplier and two months, and
   the assistant queries the cost database, compares the months, and
   explains the change in plain words: how much came from price, how
   much from volume, how much from a surcharge, and which contract
   clause or event caused it.

How it decides: the language model reads the question and picks one of
two tools — search the documents, or query the cost database. If the
model is unavailable, a keyword rule decides instead.

## How it works

- **Documents:** 10 synthetic supplier documents — master supply
  agreements, rate sheets, cost memos, and a variance-review policy —
  split into 24 chunks.
- **Retrieval:** each chunk is embedded with all-MiniLM-L6-v2 (384
  dimensions, run locally with onnxruntime) and stored in a FAISS
  index. A question is embedded the same way and matched by cosine
  similarity.
- **Generation:** the top 3 passages go to Phi-3-mini (3.8B
  parameters, int4 quantized, run locally with onnxruntime-genai) with
  a prompt to answer only from those passages and cite them. The
  generated answer is shown together with the passages it was built
  from, so it can be checked. No API key, no paid service, nothing
  leaves the machine.
- **Routing:** the same model reads each question and picks a tool —
  search_documents or query_cost_db — and replies with a JSON tool
  choice. A keyword rule is the fallback if the model is unavailable
  or its reply cannot be read.
- **Cost database:** SQLite with 6 fictional suppliers, 12 products,
  and 144 monthly cost rows (12 months of 2025). Total 2025 spend is
  $430,946.48. Each monthly amount equals quantity × unit price ×
  (1 + surcharge), checked to the cent.
- **Variance agent:** for two months it pulls the supplier's monthly
  totals and breaks the change into price, volume, surcharge, and
  interaction effects, then looks up the contract event behind it
  (for example, the steel index adjustment that raised Copperline's
  coil price 8% in June 2025).
- **Interface:** a Streamlit app with two tabs — ask the documents,
  and explain a variance (with a monthly cost chart).

## Evaluation (measured, not claimed)

I ran a fixed test set and recorded the real numbers in
`outputs/evaluation.json`:

- **Retrieval, 15 questions:** recall@1 = 0.933 (14 of 15 correct at
  rank 1), recall@3 = 1.000 (15 of 15 in the top 3), MRR = 0.967.
  The one rank-2 case is the Vantage fuel-surcharge question, where the
  top hit was the general surcharge schedule — which also states the
  Vantage 3% surcharge — and the Vantage rate sheet ranked second.
- **Variance agent, 4 questions:** 4 of 4 passed — each routed to the
  database tool, compared the right months, got the direction of the
  change right, and named the right cause.
- **Generation, 15 questions:** the model wrote an answer from the
  top 3 passages for each question, and each answer was checked
  against the passages it cites. 15 of 15 answers are grounded in the
  cited passages (the model itself judged this, and I hand-checked the
  generated answers too — they are saved in `outputs/evaluation.json`).
  One answer is awkwardly worded (the fuel-surcharge-suppliers
  question quotes fragments instead of naming the suppliers directly),
  but it invents no facts.
- **Routing, 12 questions:** the language-model router chose the
  right tool on 12 of 12 questions, versus 11 of 12 for the keyword
  rule — the comparison is recorded in `outputs/evaluation.json`. The
  rule's one miss is a question about price increases, which its
  keyword list reads as a cost change.
- **Full check suite:** 24 of 24 checks pass (`src/checks.py`,
  results in `outputs/checks_output.txt`), including the language
  model loading and generating, the LLM router picking the right tool,
  no hardcoded paths in the source, the variance decomposition
  summing to the total change for every supplier and every month pair,
  and every database amount tying out to the cent.

## How to run it

```bash
pip install -r requirements.txt
python3 src/generate_data.py   # regenerate the synthetic documents and database
python3 src/checks.py          # build the index and run the full check suite
python3 src/evaluate.py        # retrieval, generation, routing, and agent scores
streamlit run src/app.py       # open http://localhost:8501
```

The models are resolved by name and downloaded into the local Hugging
Face cache on first use: the embedding model (all-MiniLM-L6-v2, ~90 MB)
and Phi-3-mini (int4, ~2.7 GB). The project needs no API key. Set
`LLM_MODEL_DIR` or `EMBEDDING_MODEL_DIR` to point at a local copy
instead of downloading.

## Docker

I added a Dockerfile so the app runs the same way anywhere:

```bash
docker build -t product-cost-assistant .
docker run -p 8501:8501 product-cost-assistant
# open http://localhost:8501
```

The models are not baked into the image — they download from Hugging
Face on first use (about 90 MB for the embedding model and 2.7 GB for
Phi-3-mini), so the first run needs network access and a few minutes.
To run the checks inside the container instead of starting the app:

```bash
docker run --rm product-cost-assistant python3 src/checks.py --skip-llm
```

## Continuous integration

Every push and pull request runs the check suite on GitHub Actions
(`.github/workflows/ci.yml`): it installs the dependencies,
regenerates the synthetic data, and runs `python3 src/checks.py
--skip-llm`. The `--skip-llm` flag skips the five checks that need
the language model, so CI only downloads the embedding model and
finishes in a few minutes; I run the full 24-check suite, including
the language model, locally before I push.

## Project layout

```
src/
  generate_data.py   synthetic documents + SQLite cost database
  rag.py             chunking, embeddings, FAISS index, retrieval
  llm.py             Phi-3-mini (local, onnxruntime-genai)
  qa.py              generated answers from retrieved passages + citations
  agent.py           LLM tool routing + SQL tool + variance explanation
  evaluate.py        retrieval, generation, routing, and agent test sets
  checks.py          full verification suite
  app.py             Streamlit interface
data/
  documents/         10 synthetic supplier documents
  db/costs.db        synthetic cost database
outputs/
  index.faiss        FAISS vector index
  chunks.json        chunk text + sources
  evaluation.json    retrieval and agent scores
  checks_output.txt  full check results
```
