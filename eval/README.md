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
The runtime rewriting tool will be integrated in the graph milestone.

## Measurement status

No baseline accuracy or RAGAS scores have been recorded at this checkpoint.
The next checkpoint implements retrieval, answer/refusal and RAGAS measurement,
with saved per-item results, bounded calls, disk caching and resumable runs. The
existing `make eval` target depends on those upcoming scripts and is not ready yet.
