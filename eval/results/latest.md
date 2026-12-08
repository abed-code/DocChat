Run 2026-12-08 16:57 UTC · commit `6f12240` · 40 questions · answer `gpt-4.1-mini` · judge `gpt-4.1-mini` · provider `openai`

| pipeline | mode | n | errors | hit@6 | MRR | faithfulness | answer relevancy | context precision | refusal acc. | citation errors/answer | p50 ms | p95 ms | $/query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | hybrid | 40 | 0 | 0.78 | 0.62 | 0.94 | 0.86 | 0.76 | 0.97 | 0.00 | 2250 | 3533 | 0.00148 |
| baseline | vector | 40 | 0 | 0.78 | 0.60 | 0.91 | 0.86 | 0.79 | 0.97 | 0.00 | 2105 | 4027 | 0.00147 |
| graph | hybrid | 40 | 0 | 0.78 | 0.57 | 0.97 | 0.90 | 0.76 | 0.78 | 0.00 | 4320 | 7483 | 0.00173 |
| graph | vector | 40 | 0 | 0.75 | 0.54 | 0.99 | 0.89 | 0.81 | 0.75 | 0.00 | 4108 | 7136 | 0.00162 |
