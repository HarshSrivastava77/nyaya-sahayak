# NyayaSahayak

Source-grounded question answering over two selected Indian statutes, with
section citations, original PDF page links and explicit refusals when the library
does not support an answer.

The library contains the original enacted texts of Bharatiya Nyaya Sanhita 2023
and the Consumer Protection Act 2019. It is not a consolidated current-law
service or legal advice. Questions needing other laws, later rules, judgments
or personal legal conclusions are outside this library.

![Local chat UI showing a cited answer and an original PDF source card](docs/ui.png)

## Run locally

Use Ubuntu/WSL, Python 3.11, uv and Docker Desktop with Ubuntu integration.

```bash
uv sync --frozen
uv run python scripts/configure_proxy.py
```

Set `GROQ_API_KEY` privately in the generated local `.env`. A separately authorized
fallback credential can be configured through `GROQ_FALLBACK_API_KEY`. Keep both
credentials out of Git. All supported variables are listed in [.env.example](.env.example).
Free-plan quota is account-dependent; configured zero INR rates do not measure billing.

Place the two PDFs listed in [data/manifest.yaml](data/manifest.yaml) under
`data/raw/`, preserving their filenames. They are not downloaded automatically.

```bash
docker compose up -d qdrant redis
uv run python scripts/ingest.py --dry-run
uv run python scripts/ingest.py
docker compose --profile app up --build -d
```

Open **http://localhost:8080** for the UI and
**http://localhost:8080/api/docs** for the API documentation. The gateway forwards
verified visitor identities so hosted UI visitors do not all share one API limit.
Use the gateway for the complete local demo. Direct development endpoints remain
at http://localhost:8501 and http://localhost:8000; direct UI access conservatively
uses the UI server's API identity. Persistent Qdrant/Redis volumes survive restarts.

For development without API/UI containers, use two Ubuntu terminals:

```bash
make run
# Second terminal:
uv run streamlit run ui/app.py
```

Try questions about cheating, consumer complaints, `IPC 420`, or an unrelated RBI
rule to exercise retrieval, correspondence lookup and refusal. Source cards link
to official PDFs at their recorded one-based page. A legal provision's presence
in the library does not establish its current applicability.

## How it works

![Request, retrieval, verification and cache architecture](docs/architecture.png)

```mermaid
flowchart LR
    Browser --> Gateway
    Gateway --> UI[Streamlit]
    UI --> API[FastAPI and shared rate limit]
    API --> Cache[Redis exact and guarded semantic cache]
    API --> Router[LangGraph router]
    Router --> Rewrite[IPC/BNS lookup and query rewrite]
    Rewrite --> Search[Qdrant dense and BM25 RRF]
    Search --> Rank[Local cross-encoder reranker]
    Rank --> Grade[Relevance check]
    Grade --> Generate[Source-only generation]
    Generate --> Verify[Citations and grounding]
    Verify --> Answer[Validated answer or refusal]
```

The parser preserves PDF page provenance. The chunker splits at statutory section
and subsection boundaries, keeping complete source text within an 800-token cap.
Dense and BM25 embeddings are computed locally. Qdrant stores named vectors and
the source payload, including Act, year, chapter, section, URL and PDF page.

Three modes share one configurable LLM wrapper:

| Mode | Retrieval and generation |
|---|---|
| baseline | Dense top five, unchanged reference pipeline |
| hybrid | Dense/sparse RRF, then local reranking |
| agentic | Routing, verified correspondence, retrieval, relevance, bounded rewriting, generation and grounding |

Generation uses the complete prompt budget, including correspondence notes and
regeneration feedback. Unsupported citations are rejected; the agent can retry
generation once after grounding feedback. Refusals use one consistent message.
Graph call/token limits and wrapper retries prevent indefinite loops. Provider
rate limits stop requests with retry information when available.

`POST /ask` returns a typed response. `POST /ask/stream` reports graph progress,
then streams only the final validated text and response metadata. It does not
stream an unchecked draft. Both endpoints share the configured request limit.
API requests run blocking model work in a worker thread so liveness checks remain
responsive. Models are loaded lazily and reused.

Only grounded, supported answers enter the Redis cache. Exact matches avoid
embeddings and generation; semantic candidates must pass numeric/negation guards
and a separate question-equivalence check. Similarity alone cannot establish
that two legal questions are equivalent. Semantic hits can still incur a small
judge call; the API includes its observed usage in configured INR cost.

Langfuse tracing is optional. With no keys it is a no-op. Production request logs
contain operational metrics without credentials or full question/source bodies.

## Evaluation and evidence

[eval/gold.jsonl](eval/gold.jsonl) contains 100 source-checked development questions:
60 direct, 15 IPC/BNS, 10 multi-section and 15 out-of-scope. Source anchors and
PDF fingerprints make the references reviewable; independent expert certification
and a held-out test set are not claimed.

See the generated [comparison table](eval/results/TABLE.md), its adjacent JSON
files, and [evaluation instructions](eval/README.md). **Partial rows are partial
evidence, not completed benchmarks.** Per-metric counts, run configuration,
package versions, code/index fingerprints, observed tokens and configured costs
are preserved. Never edit saved scores by hand. Historical pipeline versions
remain separate; changing code or model budgets requires a new run name.

```bash
uv run python eval/validate_gold.py --check-pdfs
uv run python eval/run_retrieval_eval.py --mode hybrid --name hybrid_v1
uv run python eval/run_ragas.py --mode hybrid --name hybrid_v1 --limit 10 --max-calls 100
uv run python eval/run_refusal_eval.py --mode hybrid --name hybrid_v1 --max-calls 100
uv run python eval/make_table.py
```

Use a fixed prefix to resume an interrupted batch; increase or omit `--limit` to
expand coverage. Judge subcalls are cached on disk. Rate-limit errors preserve
completed work. Generator and judge currently share a model, and the low-quota
RAGAS profile uses no few-shot examples and answer-relevancy strictness one.
Judge errors have been observed; these scores are not verified legal accuracy.
Parent-section retrieval hits may still miss the relevant part of a split section.

The live CI smoke gate uses 15 fixed questions and fails below 0.80 faithfulness
or Hit@5, or with incomplete coverage. Configure repository evaluation secrets to
enable it. Without them the workflow explicitly reports that no live gate ran.
Fork pull requests do not receive provider secrets. Unit tests always mock
provider calls and run without those secrets.

```bash
make lint
make test
```

## Deployment

The [Dockerfile](Dockerfile) has separate API/UI targets, a non-root runtime,
health checks and preloaded CPU embedding/reranking models. The
[deployment guide](docs/deployment.md) explains the trusted gateway, secret setup,
cloud alternatives and remaining external verification. Keep API/UI backends
private behind the gateway when using forwarded visitor identities.

Public hosting, hosted-data credentials, a verified public URL and demo recording
must be established separately. Do not describe the local Docker demo as deployed.
No public quality gate, mobile-data check or Langfuse trace is claimed without
its actual evidence. [NOTES.md](NOTES.md) tracks completed checks and outstanding work.

## Repository

- `src/nyaya/ingest/`: PDF parsing, chunking and indexing
- `src/nyaya/retrieval/`: dense/hybrid search and reranking
- `src/nyaya/graph/`: routing, correspondence, grading and grounding
- `src/nyaya/api/`: typed API, streaming and visitor identity
- `src/nyaya/ui/` and `ui/`: Streamlit client and entrypoint
- `eval/`: gold labels, resumable evaluation, generated evidence and gates
- `tests/`: mocked unit and interface checks

Built with FastAPI, LangGraph, Qdrant, FastEmbed, Redis, Streamlit, RAGAS and
Langfuse. MIT licensed; see [LICENSE](LICENSE).
