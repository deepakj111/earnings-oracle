# Plan-then-execute

**Idea.** Before any research, one call writes a plan of at most 150 words: companies, fiscal years, which tool and XBRL concept gets each figure, and the calculation. Every agent (the workers, the combiner, or the single agent) gets the plan with its task and may depart from it, saying why.

**Verdict: not kept (2026-12-04).** Compared with the orchestrator alone, both graded by the same judge:

| Set | Correct, without → with plan | Median latency | Input tokens per question |
|---|---|---|---|
| Stress (60) | 56 → 55 | 169 → 123 s | 351k → 383k |
| Analyst dev (98) | 98 → 98 | 26 → 52 s | 51k → 56k |
| FinanceBench dev (51) | 46 → 46 | 35 → 34 s | 37k → 40k |

**Why it was removed.**
- No accuracy gain: -1 net question on stress, where the rule asked for +2.
- More expensive: about 9% more on stress, and more input tokens on every set.
- The rule's latency path was met only on paper. The plan made as many model calls or more (48.2 → 49.0 per stress question). The calls themselves were faster (mean 10.9 → 6.3 s) because the two runs were made on different days and cloud projects. This is a departure from the letter of the rule, recorded in [D-036](../../docs/DECISIONS.md).

**What it did help.** Figures confirmed by their citations rose from 91.2% to 95.8% on stress, but fell on the other two sets, so it is not evidence of a general effect.

**What to change next time.** A latency rule needs both runs made under the same conditions, or should count calls and tokens.

**Code and results.**
- [`plan.py`](plan.py): the planning call and prompts.
- The wiring (a `plan` flag on `run_orchestrator`, the `orchestrator_plan` runs and their test) is in commit `05df8be`; check it out to run the experiment again.
- Saved answers: `evals/results/answers/*/orchestrator_plan/`. Faithfulness: [`faithfulness/plan.json`](../../evals/results/faithfulness/plan.json). The orchestrator's labels from the same judge: [`rejudge`](../../evals/results/rejudge/gemini-3.1-pro-preview.json).
