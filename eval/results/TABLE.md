| Run | Status | Retrieval n | Answers n | RAGAS n | Hit@1 | Hit@5 | MRR@10 | Faithfulness | Relevancy | Context precision | Context recall | Citation accuracy | Refusal correct | False refusal | p50 ms | p95 ms | Avg answer INR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| agentic_local_20261206 | partial | 85/85 | 18/100 | 11/85 | 0.8471 | 0.9529 | 0.8995 | 0.5379 | 0.8302 | 1.0000 | 0.9697 | 0.7647 | 1.0000 | 0.2353 | 59905.5985 | 75251.5323 | 0.0000 |
| agentic_routefix_20261207 | partial | 85/85 | 15/100 | 10/85 | 0.8471 | 0.9529 | 0.8995 | 0.5417 | 0.8155 | 1.0000 | 0.9667 | 0.8571 | 1.0000 | 0.1429 | 59852.9953 | 66341.9110 | 0.0000 |
| agentic_v1 | partial | 67/85 | 0/100 | 0/85 | 0.8657 | 0.9552 | 0.9118 | — | — | — | — | — | — | — | — | — | — |
| baseline | partial | 85/85 | 2/100 | 1/85 | 0.7176 | 0.8941 | 0.7815 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — | 1.0000 | 1692.3943 | 1711.7790 | 0.0000 |
| baseline_citations_v2 | partial | 85/85 | 65/100 | 47/85 | 0.7176 | 0.8941 | 0.7815 | 0.4525 | 0.5122 | 0.6904 | 0.8174 | 0.5763 | 1.0000 | 0.4068 | 673.4729 | 2033.6172 | 0.0000 |
| baseline_groq_fallback_v1 | partial | 85/85 | 64/100 | 63/85 | 0.7176 | 0.8941 | 0.7815 | 0.5432 | 0.5410 | 0.6844 | 0.7778 | 0.6094 | — | 0.3906 | 815.3812 | 3135.1805 | 0.0000 |
| baseline_judge_v3 | partial | 85/85 | 2/100 | 1/85 | 0.7176 | 0.8941 | 0.7815 | 0.5000 | 0.4436 | 0.0000 | 0.0000 | 0.5000 | — | 0.5000 | 1287.2591 | 1960.4469 | 0.0000 |
| baseline_local_20261206 | partial | 85/85 | 0/100 | 0/85 | 0.7176 | 0.8941 | 0.7815 | — | — | — | — | — | — | — | — | — | — |
| hybrid_local_20261206 | partial | 85/85 | 0/100 | 0/85 | 0.8235 | 0.8941 | 0.8568 | — | — | — | — | — | — | — | — | — | — |
| hybrid_v1 | partial | 85/85 | 0/100 | 0/85 | 0.8235 | 0.8941 | 0.8568 | — | — | — | — | — | — | — | — | — | — |

Missing scores are not zero. Partial rows are not full benchmark results.
Each RAGAS metric has its own scored-item count in the run JSON; undefined scores are excluded from its mean. RAGAS n counts items with four numeric scores.
Answer latency and average cost cover successful saved answers, including refusals; judge timings and all observed completion costs (including failed attempts) are recorded separately in JSON. Refusal rates cover only completed answers in each scope.
