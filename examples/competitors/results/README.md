# What the published comparison rests on

The results are explained in [Benchmarks](../../../docs/benchmarks.md). Here is everything needed to check them.

| In `2026-12-26/company_pages` | |
|---|---|
| `passages.jsonl` | The 30 passages. They come from [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench), an invented company, MIT license (`LICENSE-EnterpriseRAG-Bench.txt`). Email addresses and phone numbers had been replaced before the test |
| `answer_key.jsonl` | 306 facts and 91 traps, written by Claude from the passages before the run. A trap is a planned, possible or denied statement |
| `relations.json` | The 28 relations and 13 classes, in the schema format of ontology-anything |
| `ours_run1.jsonl`, `ours_run2.jsonl` | Answers of this project, commit `95669f5`, also with the facts it held back and why |
| `ontology_anything_run1.jsonl`, `_run2`, `_thinking` | Answers of ontology-anything `83b10846` |
| `judged/`, `judged_thinking/` | `verdicts_a.txt` and `verdicts_b.txt` of the two judges, and `key.json`, which says which tool gave a fact |

`2026-12-26/public_texts_run1` holds the scores of the 160 public texts for each text, and the settings of both tools. The texts are not copied here, because one of the sets has another license. They are part of ontology-anything (`datasets/open-holdout`). `public_texts_run2` is the same for the second run, with 110 texts of the test split of `datasets/open`.

`2026-12-30/company_pages_qwen38` holds the same test with `qwen3.8:27b`, on the same passages, key and relations: the answers of both tools and the two judges' verdicts.

`2026-12-30/new_pages_qwen38` holds the test on 30 new passages, with the passages. There is no answer key for them. `2026-12-30/sixty_pages_qwen38` is the same with 60 more.

Recount the verdicts:

```bash
python examples/competitors/blind_judge.py score examples/competitors/results/2026-12-26/company_pages/judged
```

The list that the judges saw is made again by `blind_judge.py make`. Their instructions are in [`judge_instructions.md`](./judge_instructions.md).
