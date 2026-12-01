| Run | Status | Retrieval n | Answers n | RAGAS n | Hit@1 | Hit@5 | MRR@10 | Faithfulness | Relevancy | Context precision | Context recall | Citation accuracy | Refusal correct | False refusal | p50 ms | p95 ms | Avg answer INR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | partial | 85/85 | 1/100 | 0/85 | 0.7176 | 0.8941 | 0.7815 | 0.0000 | — | — | — | 0.0000 | — | 1.0000 | 1713.9329 | 1713.9329 | 0.0000 |

Missing scores are not zero. Partial rows are not full benchmark results.
Each RAGAS metric has its own scored-item count in the run JSON; undefined scores are excluded from its mean. RAGAS n counts items with four numeric scores.
Answer latency and average cost cover successful saved answers, including refusals; judge timings and all observed completion costs (including failed attempts) are recorded separately in JSON. Refusal rates cover only completed answers in each scope.
