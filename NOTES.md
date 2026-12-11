# NyayaSahayak build record

Scope: the full Project 1, all 14 steps. Source: supplied portfolio build guide,
shared setup on pages 1–10, sprint comparison on pages 15–16, Project 1 on pages
20–29, and finish checklist on pages 55–57. The reduced sprint is not selected:
streaming, semantic caching, the CI eval gate, and the 100-question gold set stay in scope.

User scope update, 2026-12-01: keep the active corpus to two already-downloaded
PDFs to simplify the demo and conserve the Groq free-plan allowance. Only BNS 2023
and the Consumer Protection Act 2019 are selected in [data/manifest.yaml](data/manifest.yaml).
Broader corpus requirements below are retained as the original backlog; they are
not prerequisites for this two-document version. No further PDF downloads are
needed for the current corpus. Downloaded BNSS, BSA and original IT Act files are
inactive. Supported answers and evaluation questions must match the active corpus;
questions requiring other laws or RBI directions must receive the not-found response.
These PDFs are versions of the enacted texts, not a claim of complete current-law coverage.

Groq usage requirements for later implementation: embed and search locally; send
only relevant retrieved passages, never whole PDFs; enforce a token-counted total
prompt budget that includes instructions, question, history, context and reserved
output; cap answer length; bound graph calls, rewrites and regenerations. Cache
repeated answers and judge calls, serialize live evaluations with --limit 10 during
development, and respect Retry-After with bounded retries for HTTP 429. A daily
quota exhaustion must be reported clearly without an indefinite retry loop.
Keep the original baseline/agentic comparisons; record actual calls and tokens.
Model selection and numeric token/request budgets remain pending the account's
actual limits. No free-tier capacity or model availability is assumed.
Reference: [Groq rate limits](https://console.groq.com/docs/rate-limits).

This record distinguishes implementation, local checks, live checks, and developer
review. A local test pass does not establish that a live service or evaluation works.
No metric may be written without the corresponding saved evaluation output.

## Day 0: shared setup

### Review and commit workflow, 2026-12-04

Milestone commits are now authorized by the developer's latest instruction.
The guide's independent Check and diff review remain required before advancing.
Commits must contain only the reviewed checkpoint, pass hooks and publication
audits, and use the existing configured identity. Do not batch the later work
into a baseline commit or manufacture commits to reach the planned count.

The code review found three open issues in the later uncommitted features:

- Semantic cache reuse can confuse legally different questions. With the local
  configured embedding model, theft versus attempted theft has cosine 0.962186;
  both pass the current numeric/negation signature and the 0.95 threshold.
  Require an equivalence check before semantic reuse; retain the exact fast path.
- Agent context packing omits its additional generation instructions. An offline
  replay of d31 using saved sources exceeds the 2000-token prompt limit at 2052
  tokens and returns a budget refusal before generation. Pack the complete prompt,
  including mapping notes and regeneration feedback.
- API rate limiting sees the Streamlit server's IP, so visitors to one hosted UI
  share the default 20 requests/hour allowance. Establish a trusted visitor
  identity before public deployment; do not trust arbitrary forwarding headers.

These diagnostics used no generator or judge provider calls. They are regression
evidence, not new evaluation scores. Address each at its applicable milestone.
The next checkpoint remains the isolated Step 6 judge-output-budget correction;
the full baseline, later live checks, hosting, video and final documentation
remain incomplete. Preserve the historical evaluation files unchanged.

### Workflow reconciliation, 2026-12-04

The full 57-page source guide has been reread, including the shared workflow,
24-milestone Project 1 commit plan, all Project 1 checks, and the finish checklist.
The active scope remains the full Project 1 with the previously selected two-PDF
corpus and top-three reranking budget. Other projects and the reduced sprint
scope are not selected.

Required sequence: implement one small step, run the mandatory checks, developer
independently runs that step's Check and reviews the diff, developer commits and
pushes after publication audits, then record the outcome before the next step.
Existing history must remain real; completed combined work is not split into
retroactive commits to reach a target count.

There are 12 existing commits through 48a31fe. Planned milestones 1-12 are covered
by that history, with some neighboring items combined and one citation fix added.
Milestone 13 remains partial: baseline_citations_v2 has 85 retrieval results,
65 saved answers and 47 complete judge rows. It stopped on provider rate limits
and a repeatedly truncated d53 faithfulness judge response. Those saved results
remain evidence of their original configuration and must not be edited by hand.

Work on later retrieval, graph, API, caching, tracing, UI and evaluation features
was started before this checkpoint was completed. It is preserved as uncommitted
work in progress, not accepted milestone completion. The interrupted tree requires
lint, format and unit-test verification before preparing a reviewable checkpoint.
Future changes must be organized around the source commit plan and its Checks.

Resume at Step 6: complete source/gold review and a full baseline evaluation,
with any necessary judge-budget correction tested as its own fix. A changed code
or model-budget fingerprint requires a fresh run name; do not mix historical
answers or scores into it. Only after baseline evidence and developer review are
complete should Step 7's hybrid comparison be accepted. Deployment, public CI,
video, mobile verification and final presentation remain open requirements.

Verification after recovery: the preserved main working tree passes Ruff and
149 unit tests. A separate detached review checkout at scratch/step6-review,
based on 48a31fe, contains only the six-file Step 6 judge-budget fix. Its Ruff,
format and 140 unit tests pass using the existing pinned environment. The fix
adds EVAL_JUDGE_MAX_OUTPUT_TOKENS=3072, retains the generator's 1024-token limit,
includes the judge limit in run identity, and tests cache/run invalidation and
historical configuration compatibility. No live provider calls were used for
these checks; no commit or push was performed.

Independent review in a WSL terminal:

```bash
cd /mnt/c/Users/sriva/Gen-AI/Gen-AI-Project/01-nyaya-sahayak/scratch/step6-review
export UV_PROJECT_ENVIRONMENT=../../.venv
export PYTHONPATH="$PWD/src"
uv run --no-sync ruff check . --fix && uv run --no-sync ruff format . && uv run --no-sync pytest -q
git diff --check
git diff
```

The existing environment is reused without dependency synchronization so its
editable install is not redirected away from the main checkout. PYTHONPATH selects
the isolated source for the tests. After independent developer verification
(140 tests, Ruff, formatting and diff checks), the six-file correction was
committed as 80cb961 on branch step6-judge-budget. All installed commit hooks
passed. The commit has not been pushed or merged into main. The next Check is a
full baseline run under a fresh name; historical results and later work remain
preserved, and no completed baseline benchmark is claimed.

- [x] Parent is a plain folder; Project 1 has its own repository on branch main.
- [x] Existing Git identity inspected; no placeholder identity or remote installed.
- [x] MIT license; Python ignores; local instruction and scratch exclusions.
- [x] Full source document preserved locally for requirement checks.
- [x] WSL2 Ubuntu installed.
- [x] Python 3.11, uv, Git and GNU Make verified in Ubuntu.
- [x] Docker Desktop started, Ubuntu WSL integration and hello-world verified.
- [x] Windows Node v24.22.1 and editor CLI v0.166.0 verified; editor integration is
      the guide's alternative to installing the CLI inside Ubuntu.
- [x] Shared global instructions installed outside the repository in both host
      and current Ubuntu home; existing files were not overwritten.
- [x] Both pre-commit and commit-msg hooks installed; file guards pass.
- [ ] Developer confirms Git author/committer name and email match GitHub.
- [x] Empty public nyaya-sahayak remote created, without initial README or ignores.
- [x] Main branch pushed by developer; GitHub CI is green for be961d9.
- [ ] LLM provider account and local key; spending control around INR 800/month.
- [ ] Groq account/key for cheaper routing, grading and comparisons.
- [ ] Qdrant Cloud URL/key; Langfuse public/secret keys and host.
- [ ] Render or Railway account, Streamlit Community Cloud account, Upstash account.
- [ ] Loom and Excalidraw available for the final demo and architecture drawing.
- [ ] Later-project setup retained for later: four sibling repos, data.gov.in,
      Hugging Face write token, W&B, and Neon/Supabase accounts. No sibling work is
      part of this repository; cross-project calls use configured URLs only.

Never put credentials in chat, source, commit history or screenshots. Store them in
ignored `.env` and deployment secrets; document empty variables in `.env.example`.

## Working rules for every step

1. Developer creates the step branch or commits the previous verified change.
2. Implement one small, testable step; keep changes inside this repository.
3. Inspect installed library versions and their matching APIs before coding.
4. Run `uv run ruff check . --fix`, `uv run ruff format .`, `uv run pytest -q`.
5. Developer independently runs the step's Check and reviews the diff. Resolve
   failures at their root cause and rerun; inspect unfamiliar code before proceeding.
6. Developer commits and pushes, using the plan below and auditing before each push.
7. Record what changed, what broke, and measured results in this record.

Use uv with exact dependency pins and a lockfile; Python 3.11+; type hints;
Pydantic v2 boundary models; settings from `.env`; logging rather than library print
calls; async FastAPI; httpx timeouts/retries; a single LLM wrapper. Unit tests mock
network and LLM calls. Live tests require explicit `-m live` selection. Keep large
data over 50 MB and weights out of Git. Use comments for reasons rather than obvious
operations. Preserve real commit history; no backdating or bulk artificial history.

Before every push, run the four exact publication audits from source page 8,
preserved in the local operational reference. The identity audit must contain only
the developer's name/email; the other three must have no matches. Do not weaken
the audit patterns or add publication exceptions.

## Data preparation (developer verification required)

Active two-PDF corpus:

- [x] BNS 2023 downloaded by developer; file present; official URL recorded.
- [x] Consumer Protection Act 2019 downloaded by developer; file present; official URL recorded.
- [x] Manifest selects exactly these two files; other downloads remain excluded from ingestion.
- [x] Source PDF and parsed-chunk spot-checks completed at the developer's request.
- [x] Official NCRB IPC/BNS correspondence source checked; 50 selected IPC sections
      recorded as 54 pairs without adding another corpus PDF.

Original full-corpus backlog (deferred by user request):

- [ ] Manually download official PDFs from India Code, RBI and the Gazette into
      ignored `data/raw/`; do not scrape the sites.
- [ ] Bharatiya Nyaya Sanhita 2023 (BNS).
- [ ] Bharatiya Nagarik Suraksha Sanhita 2023 (BNSS).
- [ ] Bharatiya Sakshya Adhiniyam 2023 (BSA).
- [ ] Consumer Protection Act 2019.
- [ ] Information Technology Act 2000.
- [ ] Digital Personal Data Protection Act 2023.
- [ ] Payment and Settlement Systems Act 2007.
- [ ] Five to ten RBI Master Directions covering KYC, digital lending, customer
      service and fraud reporting.
- [ ] Optional corpus additions decided: Code on Wages 2019 and Code on Social
      Security 2020. Optional means they are not silently assumed to exist.
- [ ] Manifest entry per PDF: file, act, year, exact official source_url.
- [x] About 50 IPC/BNS mappings copied from the official correspondence table;
      columns old_code, old_section, new_code, new_section, title. Include commonly
      requested sections 420, 302, 376, 498A, 506, 379, 406, 304B, 354 and 509.
      Do not infer mappings from memory.

## Step 1: scaffold

- [x] src/nyaya package, settings loading `.env`, import/settings smoke test.
- [x] Title-only README, initial notes, Makefile install/lint/test/run/eval/docker-up.
- [x] CI on push/PR: checkout v4, setup-uv v5, sync, Ruff, pytest.
- [x] Pre-commit configuration with Ruff, formatter and both publication guards.
- [x] Exact-pinned base dependencies: ruff, pytest, pytest-asyncio, pydantic,
      pydantic-settings, python-dotenv, httpx, tenacity.
- [x] All Project 1 additions installed: pymupdf, pyyaml, qdrant-client, fastembed,
      fastapi, uvicorn, langgraph, langchain-core, openai, ragas, redis, langfuse,
      streamlit. Lockfile saved; hooks installed.
- [x] `uv sync` and `uv run pytest -q` pass; output recorded below.
- [x] Developer checks locally, commits, pushes and confirms green remote CI.

## Step 2: settings, models, LLM and costs

- [x] Settings and example variables: OPENAI_API_KEY, GROQ_API_KEY, LLM_MODEL,
      JUDGE_MODEL, EMBED_MODEL, QDRANT_URL, QDRANT_API_KEY,
      QDRANT_COLLECTION=laws, REDIS_URL, LANGFUSE_PUBLIC_KEY,
      LANGFUSE_SECRET_KEY, LANGFUSE_HOST, TOP_K_RETRIEVE=20, TOP_K_RERANK=5,
      MAX_REWRITES=2; inexpensive configured default model.
- [x] Chunk: id, act, year, chapter, section_no, section_title, text, source_url,
      page_start; Citation: act, section_no; AskRequest: question, optional top_k;
      AskResponse: answer, citations, sources, route, latency_ms, cost_inr, cached.
- [x] Central chat wrapper returns text and usage; model/temperature/response_format
      options; structured chat_json validates Pydantic outputs; tenacity retries.
- [x] groq/ prefix routes through the Groq OpenAI-compatible endpoint.
- [x] Configurable per-model INR prices per million input/output tokens; cost helper.
- [x] Mocked-client, model, configuration and cost tests pass (27 tests).
- [x] Developer runs the live 'Say hi' wrapper check.
- [x] Developer independently runs the latest tests and local ingestion dry run.

2026-12-01 live check: the developer received 'Hi!' from Groq with 78 input
tokens and 16 output tokens. Configured cost was INR 0 using the configured
free-plan rates. This verifies connectivity, not legal-answer quality or billing.

2026-12-01 implementation: model defaults to groq/openai/gpt-oss-20b, with
structured JSON-schema requests and local Pydantic validation. Schema support was
checked against the provider documentation; the greeting check confirmed model
availability for this account. Every call uses the central wrapper and returns measured
input/output usage. capture_usage also retains per-model usage for structured
calls and rejected/truncated completions. Missing usage is an error; an unknown
price is an error. Configured zero rates represent the selected free-plan setup,
not a paid-price comparison or measured benchmark.

User budget override: TOP_K_RERANK defaults to 3 instead of the source guide's 5.
Estimated prompt budget is 2,000 tokens, maximum completion 1,024 tokens including
any reasoning, and at most two attempts per wrapper call. The cl100k estimate
includes serialized messages and schemas plus framing allowance; it is not the
provider tokenizer or an account-wide quota tracker. SDK automatic retries are
disabled. Retry-After is honored within the configured maximum wait; longer waits
and explicit daily-quota failures return immediately. Authentication failures do
not retry. Incomplete responses and invalid JSON fail without extra generation.
Graph-wide request budgeting and total prompt/output budget enforcement remain
for integration; this wrapper bounds each individual call.

Use `uv run python scripts/check_llm.py --config-only` to check that a key loads
without contacting a provider. To run the guide's live greeting check, omit
`--config-only`; this sends a small request and prints the answer, token usage and
configured cost. Run from the project root so the local .env can be found. Local
configuration is left untouched, ignored by Git, and never included in output.

References: [provider compatibility](https://console.groq.com/docs/openai),
[models](https://console.groq.com/docs/models),
[structured output support](https://console.groq.com/docs/structured-outputs).

## Step 3: parsing and section-aware chunking

- [x] PyMuPDF parser returns page-numbered text; removes repeated edge lines on
      over 50% of pages and page numbers; NFKC and whitespace normalization.

Parser implementation: uses installed PyMuPDF 2.2 and preserves line breaks and
one-based PDF page numbers, including blank pages. Only the top/bottom 10% of a
page (capped at 90 points) is eligible for margin removal. Repeated lines require
at least two pages, with changing numeric header fields normalized for matching.
Body text is retained even when it matches a repeated header. Textless PDFs fail
with an OCR requirement; OCR is not implemented in this step. Local checks cover
both manifest PDFs. Text coordinates are retained so the chunker can attach
Gazette side headings to their section starts. Extraction uses no provider calls.
- [x] Detect chapter and numbered titled sections; keep subsections, explanations
      and illustrations with their section; one chunk per section.
- [x] Above 800 cl100k tokens split at subsection boundaries with one-subsection
      overlap, retaining section number; prepend Act/Chapter/Section/title header.
- [x] RBI fallback recognizes numbered paragraphs, including 2.1.
- [x] Dry-run reads manifest, saves chunks.jsonl, reports counts and three samples
      per file. Tests check a three-section fixture and explanation boundaries.
- [x] Review 20 selected chunks against the source PDFs, including BNS 318 titled
      Cheating; the developer delegated this review. The guide's approximately
      95% target is a spot-check goal, not a measured quality benchmark.

2026-12-01 chunker implementation: titles are attached using PDF coordinates;
marginal Act references remain text rather than becoming titles. Both spaced and
unspaced section markers are supported. Terminal Gazette publication notices are
excluded. Chunk IDs use UUID5 over Act/year/version/section/part and split parts
keep their actual starting PDF page. The manifest records expected section
counts, and ingestion fails on missing or duplicate sections or absent titles.
Circular fallback is available with kind: circular; the selected corpus still
contains only two Acts.

The 800-token cap includes the repeated Act/Chapter/Section/title header. A whole
previous subsection is overlapped when it fits alongside the next subsection.
When their combined size cannot fit, overlap is omitted with a logged warning;
an individually oversized subsection is split at word boundaries where possible,
preserving all characters. These explicit fallbacks keep the token cap intact.
The guide's single-chunk BNS 318 example exceeds that cap in the selected PDF:
Section 318 is therefore two chunks, both titled Cheating, starting on PDF pages
86 and 87. No statutory body text is truncated to force a single chunk.

The local dry run found all 358 BNS and 107 Consumer Protection sections and
wrote 382 and 118 chunks respectively. The measured maximum was 800 cl100k_base
tokens including headers. These counts are extraction checks, not answer-quality
metrics. Run uv run python scripts/ingest.py --dry-run; data/chunks.jsonl remains
ignored. Source review of 20 samples is complete; no quality percentage has been
assigned. Titles were visually compared with rendered original PDF headings.
Chapters and page bounds were checked against the originals, and sampled body
text was checked in source order while ignoring whitespace and the placement of
marginal Act references. These checks establish source correspondence for the
selected samples, not an exhaustive proof of completeness or legal currency.

Known extraction limitation: the BNS PDF text layer contains joined words such
as ThisAct, intoforce and herebyrepealed. Those strings also occur in direct
PyMuPDF extraction from the original PDF. They are preserved rather than changed
using guessed word boundaries. Marginal references such as 10 of 1897 remain in
body text, although their extracted order can differ from the printed layout.

## Step 4: hybrid index

- [x] Compose Qdrant :6333 and Redis :6379 with persistent volumes.
- [x] laws collection has named cosine dense and BM25 sparse vectors; dense size
      matches configured model; payload indexes on act and section_no.
- [x] Support OpenAI text-embedding-3-small and a supported local bge-m3-compatible
      model; sparse model Qdrant/bm25; batch embeddings and deterministic uuid5
      IDs from act/section/part for idempotent upserts.
- [x] Every payload contains all eight required fields, including text.
- [x] Full ingest prints totals and elapsed time; mocked-Qdrant tests.
- [x] Count and payload verified in Qdrant dashboard after make ingest;
      repeat ingest verifies idempotency.

2026-12-01 implementation: checked installed qdrant-client 1.20.0, fastembed
0.9.1 and openai 3.61.0 APIs. Compose pins Qdrant v1.20.2 and Redis 8.12.0-alpine,
binds ports to loopback, and uses separate named persistent volumes. Redis uses
append-only persistence and its health check returned PONG. The Qdrant dashboard
showed laws ready with 500 points and named dense/sparse vectors.

The local default is now jinaai/jina-embeddings-v2-small-en: 512 dimensions and
an 8192-token context in the installed FastEmbed model registry. The initial
BGE-small default has a 512-token context and could truncate some selected
chunks. The embedding wrapper checks tokenizer overflow before inference,
rejecting inputs that would be truncated. The private embedding-model setting
was updated where it still selected the initial default. Model files are cached
under the Ubuntu user's home directory, outside the repository; no keys are
needed for the chosen public downloads.

Optional BAAI/bge-m3 uses the Xenova ONNX conversion registered through FastEmbed
with CLS pooling, normalization and 1024 dimensions. OpenAI
text-embedding-3-small uses 1536 dimensions and requires OPENAI_API_KEY separately
from Groq. Those optional routes have mocked tests; the live corpus run used
only the local Jina model and Qdrant/bm25. No Groq calls were made.

The sparse index uses the IDF modifier required by Qdrant/bm25. Collection
metadata records both embedding models. Existing model, dimension, distance or
IDF mismatches fail without recreating or deleting collections. Keyword payload
indexes exist on act and section_no. Upserts reuse chunk UUID5 IDs, process
bounded batches, validate vector output and preserve complete source payloads.

Live checks compared all 500 stored IDs and payloads against chunks.jsonl.
Repeated full ingestion preserved the point count, IDs, payload digest and
collection settings. A local dense-plus-sparse RRF smoke query about cheating
returned BNS 318 in its five results. This is a connectivity/retrieval smoke
check, not the baseline evaluation or a measured retrieval-quality score.
Unchanged-corpus reruns are idempotent; removed chunks are not automatically
pruned, so corpus/model migrations require a separately reviewed rebuild.

Verification: make docker-up; make ingest; docker compose ps. Open
http://localhost:6333/dashboard#/collections/laws to inspect the collection.
The unit suite has 75 passing tests with external calls mocked. Independent
developer verification and commits remain the next checkpoint.

References: [Qdrant release](https://github.com/qdrant/qdrant/releases/tag/v1.20.2),
[Redis release](https://github.com/redis/redis/releases/tag/8.12.0),
[FastEmbed](https://qdrant.tech/documentation/embeddings/fastembed/),
[BGE-M3 ONNX conversion](https://huggingface.co/Xenova/bge-m3).

## Step 5: preserved baseline and API

- [x] Dense-only retrieval, top five, retained separately for comparison.
- [x] All prompts in graph/prompts.py; context-only generation and required citation
      format; exact NOT_FOUND message from the source instructions.
- [x] baseline_answer returns measured latency and token-derived cost.
- [x] GET /health, POST /ask, baseline/agentic mode query parameter, initial baseline
      default, CORS for the UI.
- [x] Live cheating query returns an answer supported by BNS Section 318.

2026-12-01 implementation: checked installed FastAPI 0.165.0, Starlette 1.10.0,
httpx 0.29.0 and qdrant-client 1.20.0 APIs. retrieval/hybrid.py contains the
preserved dense_search baseline using only the named dense vector with limit 5.
It verifies the indexed model and dimensions and validates returned source
payloads. No sparse fusion or reranker is used by baseline_answer.

The baseline retrieves five candidates, then packs complete chunks into the
configured LLM prompt budget. Packing and llm.chat share the same tokenizer
estimate. Sources that cannot fit are omitted whole; if no complete source fits,
the API returns HTTP 413 before generation. Empty retrieval returns the exact
NOT_FOUND message without a provider call. Generation uses the central wrapper
once, with its existing bounded retries. Per-model prices are checked before
generation, and cost is computed from the returned input/output token counts.

Citation labels must match the Act name and section of supplied context. Names
are canonicalized and repeated citations deduplicated. Missing, nonexistent or
malformed labels cause a refusal rather than an answer with invented citations.
AskResponse.sources contains all context actually sent to generation, including
uncited context, so later context-precision evaluation is not biased by hiding
unused sources. Citation membership checks do not prove semantic grounding;
the later verifier and gold-set evaluations remain required.

The API provides async GET /health and POST /ask with mode=baseline by default.
Blocking retrieval and generation run in a worker thread, leaving health checks
responsive. A service lock serializes inference per process; models and clients
are lazily cached and closed during shutdown. Health is a liveness check, not
a dependency-readiness check. Baseline uses fixed top_k=5; other requested values
return 422. Agentic mode returns 501 until its graph is implemented. Configurable
CORS_ORIGINS permits the local Streamlit origins. Rate limits return 429 with
Retry-After when supplied; budget errors return 413, provider errors 502, and
configuration/index failures 503 without exposing credentials or provider bodies.

The final local suite has 104 passing tests with provider/network calls mocked,
including API health responsiveness during a blocked generation. Live GET
/health and POST /ask returned HTTP 200. The query 'What is the punishment for
cheating under BNS?' returned a canonical Bharatiya Nyaya Sanhita Section 318
citation. The final smoke answer covered the three-, five- and seven-year
alternatives supplied in context with their subsection numbers. Two live
generation checks were used while refining the summary instruction. The final
configured cost was INR 0 under the project's free-plan rates; this is not a
provider billing measurement or a quality benchmark.

Run make run from Ubuntu, then open http://localhost:8000/docs. Check liveness
with curl http://localhost:8000/health. The service is currently running from
the verification session; avoid starting a second process on the same port.
Independent developer checks and commit review remain the next checkpoint.

## Step 6: verified gold set and baseline evaluation

- [x] Source-checked 100-question development set and local validation command.
- [x] 100 developer-verified questions: 60 direct, 15 IPC/BNS, 10 multi-section,
      15 out-of-scope; at most 30 initially drafted from chunks, all verified.
- [x] Rows include id, question, reference_answer, expected_act, expected_sections,
      type=in_scope|out_of_scope. References checked against the actual PDFs.
- [x] Retrieval Hit@1, Hit@5, MRR@10 require matching act AND expected section.
- [x] RAGAS faithfulness, answer_relevancy, context_precision, context_recall;
      citation_accuracy; per-item rows and aggregates using configured judge.
- [x] Refusal correctness on out-of-scope and false-refusal rate on in-scope.
- [x] Results contain run/config/models/top_k, timestamp, p50/p95 latency and average
      cost; fixed random seed and disk-cached judge calls.
- [x] Each harness preserves the other harness results rather than overwriting them.
- [ ] make eval RUN=baseline MODE=baseline completes; generated TABLE.md has the
      baseline row; developer commits actual results.

2026-12-02 dataset checkpoint: eval/gold.jsonl has 60 direct questions (30 per
Act), 15 IPC/BNS correspondence questions, 10 multi-section questions and 15
out-of-scope questions. The first 30 were drafted from BNS chunks; the Consumer
Protection questions used the original PDF pages. Correspondence uses the
official NCRB table, and multi-section references combine the relevant original
provisions. References carry canonical Act/section citations. Every in-scope
expected section has a short source anchor and original PDF page; refusals carry
the exact NOT_FOUND answer and an explicit reason the requested source is absent.
Corpus SHA-256 fingerprints and page counts fix the two enacted-text snapshots.
These checks do not establish consolidated current law or expert certification.

Checked the auxiliary table against the
[official NCRB Sankalan correspondence table](https://www.ncrb.mha.gov.in/uploads/SankalanPortal/SectionTableBNS.html).
It contains 50 distinct IPC sections and 54 pairs. Separate rows retain the
offence/definition split for IPC 498A, both IPC 506 punishment subsections and
three IPC 390 robbery subsections. Correspondence does not imply identical
penalties or commencement dates. This data will support the later graph lookup;
the baseline still performs dense retrieval without query rewriting.

The validation command rejects inconsistent scope labels, duplicate questions
or IDs, missing evidence/citations, incorrect category counts and IPC labels that
disagree with the correspondence data. Run from the project root:

```bash
uv run python eval/validate_gold.py --check-pdfs
make lint
make test
```

Both original PDF fingerprints and every recorded source anchor passed. An
additional local source-order check compared all 73 chunks spanning the 56
gold-labelled sections with the original PDF text, ignoring whitespace and
marginal Act references. These are source-correspondence checks, not benchmark
scores. The required lint/format checks passed and the suite reported 117 passed.
No generation, embedding or judge provider calls were made in this checkpoint.

This is a development set with repeated provisions across question categories,
not an unseen holdout. Independent developer review remains pending. See
[evaluation instructions](eval/README.md) for source provenance and scope details.
The retrieval/RAGAS/refusal scripts, resumable provider calls, saved baseline
results and generated comparison table are the next checkpoint; make eval is not
ready yet. No evaluation score has been claimed.

2026-12-02 evaluation-harness checkpoint supersedes that implementation status:
all four evaluation entrypoints now exist, and make eval runs retrieval, RAGAS,
refusal and table generation in order. Only baseline is implemented; other mode
names fail explicitly. The generator remains dense top five. Retrieval-only
measurement requests ten results to calculate MRR@10, with Hit@1/5 over the same
ranked list. Hit requires both canonical Act and expected parent section; the
multi-section rule remains any expected section, matching the guide.

The installed RAGAS 0.4.4 collections are called through adapters for the central
wrapper and existing local embeddings. All four actual scoring implementations
are exercised with mocked judge outputs in unit tests. The low-quota profile
removes few-shot examples, uses answer-relevancy strictness 1 and records those
choices. Judge prompts retain all actual answer contexts and have a separate
4,096-token cap; production generation keeps its existing 2,000-token cap.
Generator and judge currently use the same configured model, so judge bias is a
limitation. No independent-judge quality claim is made.

Per-item JSON records merge into one named run, including the code/gold/corpus
and indexed-payload fingerprints, vector configuration, models, package versions,
prices, seed, prompt limits, per-stage timings and observed completion usage.
Resume rejects incompatible configurations. Per-run locks and atomic replacement
protect saved output. Judge subcalls are cached on disk, including work within a
partially completed metric. Successful answers are shared by RAGAS/refusal stages.
Failures are saved, never converted to refusals or zero scores. Undefined metric
outputs remain null with explicit scored-item counts. Table rows show coverage;
answer latency/cost and judge/failed-attempt costs are distinguished.

Live evaluation is serialized, paced 15 seconds between new reservations by
default, and limited to ten wrapper reservations per invocation unless overridden.
Existing wrapper retries may multiply HTTP attempts by LLM_MAX_ATTEMPTS. Limits
and provider failures stop with saved progress. Repeat the same run name after
the quota reset when necessary. A fixed --limit selects the same shuffled prefix,
not a different batch. See eval/README.md for exact commands and interpretation.

Actual saved run: eval/results/baseline.json. All 85 in-scope retrieval questions
completed locally with Hit@1 = 0.7176470588235294, Hit@5 = 0.8941176470588236 and
MRR@10 = 0.781484593837535. No provider calls were used for retrieval. These
measure retrieval on the development set, not answer accuracy. The generated
eval/results/TABLE.md labels the overall run partial.

A live --limit 1 --max-calls 3 smoke run completed one answer and the two judge
subcalls for faithfulness, then stopped at the allowance. It used three observed
completions, 3,430 prompt tokens and 464 completion tokens; configured INR cost
was zero. The selected IPC-correspondence question m03 was refused by the baseline;
this failure and its individual judge output are retained rather than hidden.
One item is not a quality benchmark. A zero-call resume preserved the answer,
retrieval results and completed metric while making no new provider calls.
Remaining answer, refusal and RAGAS coverage is still pending; do not claim a
complete baseline row or advance comparative quality claims from this sample.

Verification: Ruff and formatting passed, editor diagnostics were clear, and the
suite reported 130 passed. One deprecation warning originates inside RAGAS's
optional langchain-community import; application adapters use the installed modern
interfaces. Tests cover Act-aware ranking through rank ten, metrics through the
actual installed RAGAS scoring classes with mocked judges, cache reuse and
invalidation, interruption inside a metric, zero-call limits, pacing, JSON usage
round trips, locks, changed-config rejection, merged stages, provider failures,
strict refusal detection, undefined scores and generated tables. Provider planning
and zero-call resume checks completed; the full live quality run remains pending.

2026-12-02 citation-format correction: the developer's next batches exposed a
direct Consumer Protection repeal question (d59) being refused despite Section
107 ranking first and being included in generation context. The saved response
had citation_fixed=true. One diagnostic wrapper call with that saved context
returned a correct factual answer with the label enclosed in Unicode brackets:
`【Consumer Protection Act, Section 107】`. The existing ASCII-only parser rejected
the label and replaced the answer with NOT_FOUND. This is a formatting failure,
not evidence that the source passage was absent. The additional diagnostic call
used 1,059 prompt tokens and 68 completion tokens.

The validator now normalizes those brackets to square brackets before applying
the same canonical Act/section membership checks and citation deduplication.
Normalization is reported through citation_fixed. Abbreviations, unavailable
Acts/sections and malformed citations still fail closed. Prompts, retrieval,
source selection and gold references were not changed to improve this item.
The saved raw diagnostic response passed a local replay without another provider
call. The suite reported 138 passed; the existing upstream deprecation warning
remains. Regression cases cover the observed Consumer Protection answer, mixed
bracket styles, duplicate citations and invalid Unicode-labelled citations.

Keep eval/results/baseline.json as the pre-correction record, including the
developer's completed and partial judge work. The corrected version uses the new
run name baseline_citations_v2: changed-code fingerprints intentionally prevent
resuming the original name. A fresh local retrieval run and generated table start
that version without provider usage. No old answer or metric is manually patched
into the new run. Full corrected answer/refusal/RAGAS coverage remains pending.

2026-12-02 first ten-question quality checkpoint: the developer completed the
fixed-seed prefix for baseline_citations_v2. The saved run has all 85 retrieval
items, ten answers and ten four-metric rows. Its measured answer-sample metrics
are faithfulness 0.26666666666666666, answer relevancy 0.3729071578564889,
context precision 0.5833333332841667, context recall 0.6, citation accuracy 0.4
and false refusal 0.6. No out-of-scope items have been answered, so refusal
correctness is undefined. These ten questions are a development sample, not the
full 100-question benchmark. The overall run remains partial.

Read-only inspection of the saved answers and cached judge responses found:

- Three refused IPC/BNS correspondence questions: m03, m07 and m09. The baseline
  has no correspondence lookup/rewrite tool; that remains a graph feature.
- Two citation-validation refusals despite relevant source passages: d40 and x06.
  The stored final answers establish rejection but do not retain the original
  model output, so the exact rejected label format is unknown. No extra diagnostic
  provider calls were made for these cases and no validator rule was changed.
- d31 refused with two Section 2 chunks that did not contain the relevant online
  purchase definition. A parent-section Hit@k does not guarantee the correct
  passage of a long split section; context recall captured this miss.
- d59 returned a supported repeal answer, yet the cached faithfulness judge
  rejected the attribution to the 2019 Act even though the supplied context
  included Section 1 naming that Act and Section 107 stating the repeal. d20's
  actual punishment claims were supported, but its standalone citation label
  became an additional unsupported statement. Treat these judge outputs as
  imperfect measurements, not verified legal-error labels. Original scores are
  retained without hand correction or selective exclusion.

The saved run records 74 observed completions, 81,599 prompt tokens and 11,234
completion tokens for this work, with configured cost INR 0 under the current
free-plan prices. Reused judge-cache calls do not count as new completions.
This inspection used no provider calls. Preserve the checkpoint before expanding
coverage. The five-call allowance caused excessive manual restarts; subsequent
bounded commands may use --max-calls 30 with the existing pacing and stop on
provider errors. Full baseline answers, refusal coverage and all 85 judge rows
remain required before claiming a complete baseline comparison. Planned hybrid
retrieval, mapping and citation-verifier improvements should be evaluated as
separate versions rather than rewriting this baseline's measured failures.

## Step 7: hybrid retrieval and reranking

- [x] Qdrant prefetch dense+sparse with RRF, top 20; optional named-act filter.
- [x] Cross-encoder reranker to top five, lazy singleton, supported fastembed or
      BAAI/bge-reranker-base backend; same generation as baseline.
- [x] Hybrid mode exposed through API and evaluation.
- [x] Hybrid run saved; compare Hit@5, inspect ten worst misses if it does not
      improve; record actual deltas rather than assuming improvement.

## Step 8: LangGraph

- [x] GraphState includes question, route, rewritten_query, rewrites, documents,
      answer, citations, grounded, regen and trace; nodes append trace entries.
- [x] Structured cheap-model router: legal_question, section_lookup, out_of_scope.
- [x] Rewrite expands abbreviations, maps both IPC N and section N IPC using CSV,
      appends BNS number/title and increments rewrites.
- [x] Retrieve and rerank, batch relevance grading and filter relevant documents.
- [x] No documents: rewrite while rewrites < MAX_REWRITES, otherwise refuse.
- [x] Generate from labeled [Act, Section N] context blocks.
- [x] Grounding judge returns grounded/unsupported_claims; deterministic citation
      check must also pass. Retry generation once with feedback, then refuse.
- [x] Router out-of-scope goes straight to refusal; success terminates; bounded
      paths tested with fake states without LLM calls.
- [x] run_agentic returns AskResponse; agentic becomes API default.
- [x] IPC and out-of-scope live traces checked; agentic retrieval evaluation saved;
      full answer evaluation remains provider-limited. Report
      faithfulness/refusal/citation changes and latency/cost increases honestly.

## Step 9: validated citations

- [x] Parse [Act, Section N], match both act and section against retrieved chunks,
      attach matching snippets, official links and page_start to response.
- [x] Strip nonexistent citations, expose citation_fixed flag; parser tests.
- [x] Developer opened both manifest source URLs and verified the official BNS and
      Consumer Protection Act PDFs resolve with the expected titles and page counts.

## Step 10: SSE and Streamlit

- [x] POST /ask/stream sends graph update progress, then answer tokens, then final
      JSON with citations, sources, latency and cost.
- [x] Streamlit chat history, live statuses, expandable source cards, latency/cost,
      five sidebar examples including IPC and out-of-scope, Not legal advice text.
- [x] API_URL comes from environment; UI calls API rather than retrieval internals.
- [x] End-to-end container health check for the Streamlit entrypoint passed;
      interactive browser verification remains external.

## Step 11: cache, tracing and request logs

- [x] Redis exact-hash fast path and semantic cosine threshold >=0.95, TTL seven
      days; cached=true response; skip out_of_scope.
- [x] Langfuse request trace with per-node spans, token usage and costs; missing
      keys produce a no-op integration.
- [x] JSON log per request: route, rewrites, n_docs, grounded, latency_ms, cost_inr,
      cached. No credentials in logs.
- [x] Repeat live question returned cached=true in 1.5 ms; developer confirmation
      of a remote Langfuse trace remains external.

## Step 12: containers and CI evaluation gate

- [x] Multi-stage python:3.11-slim Dockerfile with uv, non-root user,
      predownloaded reranker, API/UI targets and /health HEALTHCHECKs.
- [x] Compose API/UI/Qdrant/Redis with .env; UI at localhost:8501.
- [x] Fifteen smoke items drawn from the verified gold set.
- [x] PR eval workflow starts services and ingests fixture corpus or uses secret
      Cloud credentials; fails for faithfulness <0.80 OR Hit@5 <0.80; posts table.
- [x] Full local Compose build, ingestion and health checks passed; remote PR
      workflow and test comment remain unrun.
- [x] Future Project 4 reusable regression action integration retained in backlog.

## Step 13: deployment

- [ ] Ingest verified corpus into Qdrant Cloud, with credentials kept in secrets.
- [ ] Configure Upstash REDIS_URL; deploy Docker API to Render or Railway with all
      example environment variables and /health check.
- [ ] Document idle cold starts if observed; configure Streamlit Cloud entrypoint
      ui/app.py and API_URL secret; export UI requirements via uv export --no-hashes.
- [x] slowapi per-IP limit 20 requests/hour on /ask; the stream endpoint shares
      the same limiter and cannot bypass the paid-query limit. Unit tests cover
      both endpoints and trusted gateway visitor identities.
- [ ] Developer verifies public UI over mobile data.

## Step 14: final evidence and presentation

- [ ] Full final agentic evaluation; generated comparison table with baseline,
      hybrid, agentic and final rows; include dataset size, judge, date and costs.
- [ ] README: problem, live demo/video/CI links, screenshots/GIF, architecture PNG
      and flow paragraph, generated results, decisions with alternatives and
      evidence, quickstart, tree, reproducible eval, limitations, stack and license.
- [ ] 90-second Loom shows cited answer, IPC/BNS query, refusal, trace and results.
- [ ] Final done checks: mobile demo; video at top; Excalidraw diagram; real eval;
      clean-clone compose; green CI+eval gate; full .env.example; no leaked secrets;
      rate limits and spend limits; publication audit; honest limitations.
- [ ] Developer can explain every file and choice; real measured resume bullets
      and LinkedIn post; GitHub profile pins and project table with demo/video/repo.

## Developer commit plan (24 milestones)

| # | Step | Commit message |
|---|---|---|
| 1 | 1 | chore(nyaya): scaffold project with uv, ruff, pytest and CI |
| 2 | 1 | docs(nyaya): add data manifest and IPC-BNS mapping table |
| 3 | 2 | feat(nyaya): settings, domain models and LLM client wrapper |
| 4 | 2 | feat(nyaya): per-model INR cost tracking |
| 5 | 3 | feat(nyaya): parse statute PDFs and strip headers/footers |
| 6 | 3 | feat(nyaya): section-aware chunker with sub-section splitting |
| 7 | 3 | test(nyaya): chunker fixtures for sections and explanations |
| 8 | 4 | feat(nyaya): Qdrant collection with dense and BM25 sparse vectors |
| 9 | 4 | feat(nyaya): idempotent ingest pipeline with compose services |
| 10 | 5 | feat(nyaya): baseline dense RAG and /ask endpoint |
| 11 | 6 | data(nyaya): add 40-question gold evaluation set |
| 12 | 6 | feat(nyaya): retrieval eval (Hit@k, MRR) and RAGAS harness |
| 13 | 6 | eval(nyaya): record baseline results |
| 14 | 7 | feat(nyaya): hybrid RRF search and cross-encoder reranking |
| 15 | 7 | eval(nyaya): record hybrid retrieval results |
| 16 | 8 | feat(nyaya): LangGraph router, query rewriter and IPC-BNS tool |
| 17 | 8 | feat(nyaya): relevance grading loop and grounding check |
| 18 | 8 | eval(nyaya): record agentic pipeline results |
| 19 | 9 | feat(nyaya): citation parsing and validation in responses |
| 20 | 10 | feat(nyaya): Streamlit chat UI with source cards |
| 21 | 10 | feat(nyaya): Langfuse tracing on graph nodes |
| 22 | 12 | build(nyaya): Dockerfiles and full compose stack |
| 23 | 13 | chore(nyaya): rate limiting and deployment config |
| 24 | 14 | docs(nyaya): README with architecture, results and demo |

Source discrepancy: milestone 11 names 40 questions, while the full Step 6 requires
100. Build 100 for this scope and use an accurate commit description when completed.
The source has no separate cache/SSE milestone; include them in their actual
feature milestones. Additional real bug-fix commits are explicitly permitted.

## Troubleshooting and schedule

Use installed-version APIs and source/docs for import problems. Keep unrelated
changes out of each step; use a focused diff. If mocks hide a problem, run an explicit
live test. For repeated failures, explain the root cause before changing code.
Prototype confusing graph behavior in ignored scratch code. Check dataset leakage,
independent judge/generator choices and ten samples when scores seem implausible.
Use multi-stage containers, CPU-only model dependencies and build caches to reduce
image size. Check hosting logs, required secrets, 0.0.0.0/PORT and memory on deploy
failures. Use inexpensive models, cached judge calls, --limit 10 while iterating and
full evaluation at milestones; record API spending.

The full guide budgets approximately three weeks for Project 1. The optional sprint
budgets 10–12 hours/day, preparation the previous evening, and timeboxes with
deferred extras. No full-scope feature is marked deferred here. Evaluation and
deployment remain required. The broader timeline places profile/resume setup in
week 3 and later-project applications/interviews afterward.

## Verification log

- 2026-12-01: Initialized the independent repository and local-only source/rules.
  Existing Windows Git identity inspected. Ubuntu installation completed. Windows
  dependency installation hit a cache permission error before creating a runtime;
  setup moved to the required Ubuntu environment. No application metrics exist yet.
- 2026-12-01: Ubuntu Python 3.11.18, uv 0.13.10, Git 2.53.0 and GNU Make 4.4.1
  verified. All required direct dependencies exactly pinned; uv.lock saved.
  Installed versions inspected: Pydantic 2.14.4, pydantic-settings 2.16.3,
  Streamlit 1.67.0, Ruff 0.17.6, pytest 9.2.0. Version-matched UI documentation
  discovered locally. Docker Engine 29.1.3 and Ubuntu integration verified;
  hello-world completed. Global rules and Git hooks installed.
- 2026-12-01: Initial checks: Ruff passed, formatting applied, pytest reported
  `1 passed in 1.19s`; pre-commit file checks passed. Explicit function scope added
  for asynchronous fixtures after pytest reported its future-default warning.

## First checkpoint: how to verify and continue

From PowerShell, enter Ubuntu:

```powershell
wsl -d Ubuntu
```

Then use the Linux terminal for all project commands, including Git commits,
because the virtual environment and hooks were installed in Ubuntu:

```bash
cd /mnt/c/Users/sriva/Gen-AI/Gen-AI-Project/01-nyaya-sahayak
uv sync
make lint
make test
git status --short
```

Open this project folder as the editor workspace, using the WSL extension when
available. The Windows editor cannot directly execute the Linux virtual
environment; select the Ubuntu environment in a WSL window. The parent remains
a plain folder. Only install/lint/test work at this checkpoint; run/eval/ingest/
docker-up are command targets for later implementation, not completed features.

After independently checking the files and tests, the developer stages, reviews
and commits the first milestone:

```bash
git add -A
git diff --cached
git commit -m "chore(nyaya): scaffold project with uv, ruff, pytest and CI"
```

Create the empty public repository on GitHub. Add its actual URL as origin, run
the source page-8 audit, and push with `git push -u origin main`. Confirm a green
CI run on GitHub. Do not substitute a placeholder username or claim remote CI
passed before the actual run. If any check fails, preserve the full error and
resolve it before advancing.

Next implementation checkpoint: Step 2 (configuration, models, provider wrapper,
costs). Select the provider and store keys only in the ignored local `.env` file
when needed. Source PDF downloads, official mapping verification, gold labels,
live evaluations, remote CI and deployment remain visibly pending above.

### Shell path correction

2026-12-01: Developer verification exposed `make: uv: Permission denied` in the
default Ubuntu shell. The Linux executable worked at its absolute location, but
that directory was absent from the default PATH. Earlier setup scripts explicitly
extended PATH, masking this problem. Installed the existing executable at
`/usr/local/bin/uv`, which is already on the standard PATH. Reproduced the default
shell environment without a PATH override: `make lint` passed and `make test`
reported `1 passed in 0.51s`. No application code changed.

2026-12-01: The developer's first staging attempt was blocked by Git's ownership
check: the Windows-mounted repository reported owner UID 1000 while the active
Ubuntu shell ran as root. Added this repository's exact Linux path to that user's
global safe.directory configuration and verified Git status and whitespace checks.
Connected origin to https://github.com/HarshSrivastava77/nyaya-sahayak.git.
Staging, committing and pushing remain developer actions.

2026-12-01: Repaired Ubuntu's default login: WSL registration pointed to missing
UID 1000, while the developer account sriva exists at UID 1001. Set the default
user to sriva through WSL's management command. Copied the existing Python 3.11.18
runtime to /opt/nyaya-python and repointed the virtual environment with
--allow-existing, preserving installed packages. Configured the normal account's
repository trust and Windows credential helper, and installed its shared global
rules. Existing source files, downloaded PDFs and local credentials were preserved.

## 2026-12-06 local completion checkpoint

The supplied 57-page build guide was read end to end. The current tree contains
the full local Project 1 implementation: ingestion, dense and hybrid retrieval,
reranking, bounded agentic routing and grounding, citation validation, SSE,
Streamlit, Redis caching, Langfuse no-op tracing, rate limiting, Docker targets,
fixture smoke evaluation and CI workflow.

The Makefile `docker-up` target now starts the documented `app` profile, and
`ui/requirements.txt` is generated from the frozen production dependency export.
Local verification passed Ruff, formatting, 155 tests, gold/PDF source validation,
the 15-question smoke fixture build, and Compose configuration was checked where
Docker is available. No evaluation result JSON was edited or fabricated.

External completion remains developer-owned: only the Groq key is configured
locally. Qdrant Cloud, TLS Redis, Langfuse,
public hosting, mobile verification, live full-set evaluation, and demo recording
still require their respective accounts/secrets and cannot be claimed from local
checks.

Runtime verification added after that checkpoint: Docker Desktop was started and
the current checkout rebuilt successfully for the API/UI targets. Qdrant returned
healthy with Redis `PONG`; full ingestion processed 500 chunks (382 BNS, 118
Consumer Protection) and Qdrant contained 500 points with every required payload
field. The non-root image now creates and owns its writable `data` and `eval`
directories.

The rebuilt gateway passed a live cited Section 103 answer (first request
uncached, second request `cached=true` in 1.5 ms), IPC 420 -> BNS 318 correspondence
with a grounded citation, and the exact out-of-scope refusal through the
`route->refuse` path. Retrieval-only generated runs for all 85 in-scope items:
baseline Hit@5 0.8941, hybrid 0.8941, and agentic 0.9529. These values are stored
by the evaluation scripts in `eval/results/` and included in the generated table.

The full answer/RAGAS benchmark is still not claimed: it requires hundreds of
provider calls and the configured free-plan key has previously hit rate limits.

## 2026-12-07 corrected evaluation checkpoint

The Groq structured router returned a prose classification for one ordinary
Consumer Protection question, which the provider rejected with
`output_parse_failed`. The LLM wrapper now classifies that provider response as
a structured-output error, and the agentic router uses a bounded deterministic
corpus-aware fallback only for that failure. Regression tests cover the provider
error and Consumer Protection, out-of-scope and IPC fallback classifications.

The previously failing question now completes live through route, rewrite,
retrieve, grade, generate and ground with a grounded Consumer Protection Act
Section 21 citation. Ruff, formatting and 157 unit tests pass. Because the code
fingerprint changed, a fresh `agentic_routefix_20261207` run was created rather
than mixing records with the earlier `agentic_local_20261206` run. The corrected
run has 85/85 retrieval items, 15/100 answers, 10/85 complete RAGAS rows and
14 completed refusal-stage items; `eval/results/TABLE.md` remains partial.

The corrected refusal stage stopped on the provider's HTTP 429 rate limit after
saving its completed records. Full answer, RAGAS and refusal coverage therefore
remain unclaimed until the provider quota resets or another authorized
credential is configured.

The optional GROQ_FALLBACK_API_KEY remains documented for a separate Groq
credential. It is used only after a quota response, within the existing bounded
attempt budget; credentials are excluded from logs and evaluation identities.
2026-12-11 | item 7 | A model NOT_FOUND reply was regenerated with misleading feedback, wasting a call | ground edge now refuses when the model itself declined (model_refused flag) | test_model_not_found_reply_is_final_and_not_regenerated
2026-12-11 | item 9 | API failures were converted to safe HTTP errors but never logged | process_captured now logs request id, mode, endpoint, error type and traceback frames (no message or question text) | test_unexpected_errors_are_logged_without_question_text_or_message
2026-12-11 | item 18 | CI skipped the format check and unlocked sync; local envs (.venv-local, .uv-cache) were not ignored by git or Docker (836 MB build context) | added both ignores, ruff format --check and uv sync --frozen to CI | test_local_environments_are_ignored_by_git_and_docker, test_ci_checks_formatting_and_installs_from_the_lockfile
2026-12-11 | item 2 | Any question mentioning IPC got only the correspondence line (e.g. 'punishment under IPC 302' returned no penalty) | deterministic answer now only for correspondence-style or bare IPC questions; others go to the generator with mapping notes | test_substantive_ipc_questions_are_left_to_the_generator, test_pure_mapping_questions_get_the_deterministic_answer (existing 'Explain IPC 307' case reworded to a correspondence question)
2026-12-11 | item 4 | LLM out_of_scope verdicts were overwritten by the keyword fallback, so only 11 keywords could refuse early | route node now keeps the LLM verdict; fallback only fills a missing act/query or covers LLM output failure | test_llm_out_of_scope_verdict_is_not_overridden_by_the_keyword_fallback
2026-12-11 | item 5 | Grader finding nothing relevant never triggered a retry (documents fell back to the unfiltered set) and the initial rewrite counted against MAX_REWRITES | empty relevance now retries retrieval until max_rewrites; rewrites counts retries only | test_grader_finding_nothing_relevant_triggers_a_retry_retrieval, test_retries_are_bounded_and_counted_apart_from_the_initial_rewrite (existing bounded test updated: empty retrieval now makes 3 attempts, 1 initial + 2 retries)
2026-12-11 | item 12 | Agent budget exhaustion returned the not-found refusal, so users and eval counted a processing limit as a legal refusal | agent now answers with BUDGET_EXHAUSTED (prompts.py) and route budget_exhausted; never cached | test_request_budget_refuses_without_unbounded_calls (existing test updated: expects the distinct message and route)
2026-12-11 | item 13 | Fallback router matched keywords as substrings ('multiple' hit 'ipl', 'arbitrary' hit 'rbi') | out-of-scope keywords now matched as whole words via one compiled regex | test_fallback_keywords_match_whole_words_only, test_fallback_still_refuses_whole_word_keywords
2026-12-11 | item 19 | Every request re-read the IPC mapping CSV, recompiled the LangGraph graph and built a new provider client | mapping parsed once per file+mtime, graph compiled once in the service constructor with per-request budget/progress in a ContextVar, provider clients cached per credential | test_mapping_table_is_parsed_once_per_file, test_graph_is_compiled_once_and_reused_across_requests, test_provider_client_is_reused_across_calls (test_llm fixture updated: the shared client is no longer entered as a context manager)
2026-12-11 | item 10 | Eval pacing sleeps (15 s per LLM call) were counted in agentic answer latency (p50 ~60 s vs ~1.7 s baseline); runs saved before this commit still include them | CallBudget records time slept and the runner subtracts it from answer and judge attempt latency | test_budget_records_time_spent_throttling, test_agentic_answer_latency_excludes_throttle_sleep
2026-12-11 | item 8 | Agent, baseline, retriever, reranker and cache held a lock for the whole request (one request at a time) and nothing bounded total request time | locks now guard lazy initialisation only (Qdrant REST client is a thread-safe httpx client; ONNX Runtime session.run is thread-safe); REQUEST_TIMEOUT_SECONDS adds an API deadline (504) and the agent stops calling the provider after it | test_agentic_requests_run_concurrently, test_baseline_requests_run_concurrently, test_reranker_scoring_is_not_serialized, test_hybrid_search_is_not_serialized, test_agent_stops_calling_the_provider_after_the_request_deadline, test_api_returns_a_safe_504_when_the_request_deadline_passes
2026-12-11 | item 14 | Agentic retrieval eval skipped the Act filter that production applies after routing, so its Hit@k did not describe production retrieval | eval now passes the deterministic router's Act (fallback_route) to retrieval; the LLM router's Act is not used because the retrieval stage makes no provider calls; earlier agentic runs are not comparable | test_agentic_retrieval_eval_applies_the_routed_act_filter
2026-12-11 | eval archive | All 10 saved runs were partial (0-65 of 100 answers) and several predate the latency and act-filter fixes | moved to eval/results/archive/ (not read by make_table) and regenerated TABLE.md with make_table.py; no result values edited | n/a
