# Evaluation dataset

[gold.jsonl](gold.jsonl) contains 100 questions: 60 direct (30 per Act), 15
IPC/BNS correspondence, 10 multi-section and 15 out-of-scope. The guide's required
six fields are retained; category, source evidence, IPC section and scope reason
make the labels reviewable. In-scope references cite the canonical Act name and
every expected parent section. Subsection detail remains in the reference answer
and correspondence table; indexed chunks use parent section numbers.

The first 30 direct questions were drafted from extracted BNS passages. The
remaining direct questions were written against original Consumer Protection PDF
pages; correspondence questions use the official table; multi-section questions
combine the relevant original provisions. Out-of-scope references use the exact
application refusal. This is a source-checked development dataset. Independent
developer review is still pending; it is not a held-out or expert-certified test.
Do not tune prompts against these labels and describe the same set as unseen data.

Each in-scope row has a short anchor and one-based original PDF page for every
expected section. Anchors are navigation aids, not complete supporting quotations
for every reference claim. Review the whole provision and its exceptions, including
continuation pages. [corpus.json](corpus.json) fixes the two original enactment
files by SHA-256 and page count. These are not consolidated current-law texts;
later rules, notifications, amendments and judgments are outside this snapshot.
The out-of-scope set includes requests that specifically require such missing
sources. General consumer-law questions remain in scope.

From the project root in Ubuntu:

```bash
uv run python eval/validate_gold.py
uv run python eval/validate_gold.py --check-pdfs
make test
```

The first command validates structure, the exact category distribution, unique
IDs/questions, evidence coverage, citations and correspondence labels without
requiring downloaded PDFs. The second also checks the local PDF fingerprints and
finds every anchor on its recorded page, allowing only NFKC and whitespace
normalization. Neither command calls a provider. Passing these checks does not
establish semantic accuracy, legal currency or application answer quality.

## Correspondence provenance

[ipc_bns_mapping.csv](../data/ipc_bns_mapping.csv) records 50 distinct IPC sections
as 54 IPC/BNS pairs. Numbers were checked on 2026-12-02 against the official
[NCRB Sankalan corresponding-section table](https://www.ncrb.mha.gov.in/uploads/SankalanPortal/SectionTableBNS.html).
Titles are short navigation descriptions, not quotations of every official heading.
Separate rows preserve IPC 498A's offence/definition, IPC 506's two punishment
subsections, and IPC 390's three robbery subsections. Parent-section labels in gold
questions deliberately do not discard this detail from reference answers.

The official table is marked for reference only. Correspondence does not imply
identical elements, penalties or applicability dates. In particular, mapping IPC
304A to parent Section 106 does not establish commencement of every subsection.
The table is an auxiliary lookup; no third PDF is added to the retrieval corpus.
The agentic graph now performs the correspondence lookup and query rewrite at
runtime; baseline and hybrid intentionally retain their fixed retrieval paths.

## Running evaluations

Start Qdrant and ingest the same two-PDF corpus first. API startup is unnecessary:
the scripts call the same retrieval and graph services directly. Evaluation supports
`--mode baseline`, `--mode hybrid`, and `--mode agentic`; each run records its mode
and code/index fingerprints separately.

```bash
# Plan without contacting Qdrant, loading models or calling a provider.
uv run python eval/run_ragas.py --mode baseline --name baseline_citations_v2 --limit 10 --dry-run

# All 85 in-scope questions; local embeddings and Qdrant only.
uv run python eval/run_retrieval_eval.py --mode baseline --name baseline_citations_v2

# Real generator/judge calls; bounded and resumable.
uv run python eval/run_ragas.py --mode baseline --name baseline_citations_v2 --limit 10 --max-calls 5
uv run python eval/run_refusal_eval.py --mode baseline --name baseline_citations_v2 --limit 10 --max-calls 5
uv run python eval/make_table.py

# Full target. Several bounded invocations may be needed to finish.
make eval RUN=baseline_citations_v2 MODE=baseline
```

The saved `baseline` run predates the Unicode citation-bracket correction and is
retained unchanged as historical evidence. Use `baseline_citations_v2` for the
corrected validator. Code fingerprints prevent resuming the older run with this
code; answers and scores from the two versions must not be mixed. Judge subcall
caches may still be reused when their complete inputs and settings are identical.

`--limit` selects a fixed, shuffled prefix with EVAL_SEED (default 42), not the
next unprocessed batch. Repeating the same command resumes that prefix; increase
or omit the limit to cover more questions. Retrieval/RAGAS use the in-scope set;
refusal evaluation covers all questions to measure both refusal correctness and
false refusals. Both share saved answers, so a completed answer is never generated
again within the same run. Generation still uses the unchanged dense top-five
baseline and its 2,000-token prompt budget. Retrieval-only scoring requests ten
dense results to compute MRR@10; Hit@1 and Hit@5 use that list's first one/five.
This is separate from the five-source generation query.

Each script merges its records into `results/<name>.json` after every item or
metric. The result includes the dataset, corpus, code and indexed-payload hashes,
embedding/vector configuration identity, package versions, models, prompt budgets,
prices, seed, top-k, timestamps, ranked sources, actual answer contexts, per-item
scores, observed token usage, configured costs and failures. The index is checked
against the local chunk payloads. Its fingerprint covers payloads and vector
configuration, not the full stored vector contents. A changed model, code, labels,
prices or index requires a new name. Invocation limits and pacing may change while
resuming. Never edit result JSON by hand or merge incompatible runs.

EVAL_MAX_CALLS defaults to 10 per script invocation. A new answer reserves one
wrapper call conservatively, even if retrieval finds no context; each uncached
judge subcall reserves one. Cache hits use no call allowance. The wrapper's
existing retries remain bounded by LLM_MAX_ATTEMPTS, so HTTP attempts may exceed
the allowance by that factor. EVAL_CALL_INTERVAL_SECONDS defaults to 15 between
reservations; it is pacing, not an account-wide token-quota predictor. A provider
429 or other failure stops the script with exit code 2 after saving progress.
Wait for the applicable quota reset before resuming; an exhausted allowance also
exits 2. `make eval` stops on that exit, preserving earlier stages. Run the table
script separately to display partial progress. Use `--max-calls 0` to prohibit
new answer/judge calls. Run live evaluations serially.

Judge subcalls are cached under ignored `.cache/judge/`, including successful
subcalls within an interrupted metric. Cache keys include exact prompts, schemas,
judge model, output limit, prompt budget and adapter version. A resumed metric
reuses those subcalls. Unit tests mock provider calls; test fixture scores are
never written to repository results. Per-run lock files prevent concurrent writes;
after a crash, remove a stale lock only after checking its recorded PID is no
longer running. JSON writes use a temporary file and atomic replacement.

## Metrics and interpretation

Hit@1, Hit@5 and MRR@10 require the exact Act AND an expected parent section.
Multi-section retrieval uses the guide's any-expected-section hit rule, not
all-section coverage. Citation accuracy is the share of completed in-scope answers
with at least one citation matching both Act and expected section; it does not
prove every claim is grounded. Refusal detection requires the application's exact
NOT_FOUND text after trimming. Provider failures are not counted as refusals.

RAGAS 0.4.4 collections implement faithfulness, answer relevancy, reference-based
context precision and context recall. Adapters route every judge call through
the central wrapper and use the configured local embedding model for question
similarity. The low-quota profile removes RAGAS few-shot examples and uses answer
relevancy strictness 1 instead of 3; metric instructions and scoring formulas are
unchanged. This profile is recorded in results and must stay constant across
comparisons. Judge prompts have a separate 4,096-token cap through
EVAL_JUDGE_PROMPT_TOKEN_BUDGET. Sources are never silently truncated to fit it.
Missing context and non-finite RAGAS outputs are recorded as undefined (`null`),
excluded from metric means and shown through per-metric sample counts. Other
metric failures stop and remain resumable. Undefined metrics keep the run partial.

The current configured judge and generator are the same Groq model. This is a
cost-conscious development comparison with correlated-judge bias, not independent
legal validation. An independently configured judge requires its own price entry
and a new run name. The evaluation currently requires local embeddings so that
embedding-provider spending is not silently omitted.

`results/TABLE.md` is generated exclusively from saved results. Every row shows
coverage and complete/partial status. Missing scores stay empty rather than zero.
Answer p50/p95 and mean configured INR cost cover completed answers; retrieval
latencies and judge/failed-attempt costs are separate JSON fields. Cost uses the
configured model rates and observed completion usage; zero free-plan rates do not
measure provider billing. Judge timings and failed attempts are not folded into
answer latency. No complete baseline quality result should be claimed until all
85 retrieval items, 100 answers and 85 four-metric judge rows are present.
