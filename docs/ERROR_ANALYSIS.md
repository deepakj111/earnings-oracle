# Error analysis: FinanceBench dev answers

Every wrong or declined answer in the dev runs that have documents (oracle and both retrieval budgets) has a cause, and every number here is reproducible. Closed-book misses are counted but not tagged:

```bash
python -m finrag.evals.error_analysis fb_dev_answers
```

- **Cause tags:** [`evals/analysis/fb_dev_answers_causes.csv`](../evals/analysis/fb_dev_answers_causes.csv), one row per miss, written by the author from the question, the answer, the judge's reason and the filing. This is analysis, not a label any score depends on (D-024).
- **Output:** [`evals/results/error_analysis/fb_dev_answers.json`](../evals/results/error_analysis/fb_dev_answers.json).
- **The script refuses** to run if a miss has no cause, or if a cause is recorded for an answer that is now correct.

**Scope.** These are 51 dev questions over four settings (closed-book, oracle evidence, and retrieval at 2,000 and 4,000 words; D-018), so every figure below is a handful of cases. This analysis says where to look, not how often each failure happens in general. The test split (99 questions) gets the same analysis once, after its runs.

## Outcomes per question

One letter per setting, in the order closed-book / oracle / RAG 2,000 / RAG 4,000: **c** correct, **i** incorrect, **d** declined, **u** unjudged.

| Pattern | Questions | Reading |
|---|---|---|
| `cccc` | 28 | right everywhere, closed-book included |
| `iccc`, `dccc` | 8 + 8 | wrong or declined closed-book, right with any context: what retrieval buys |
| `iiii`, `diii` | 1 + 1 | wrong even with the gold pages: both are disputed gold answers |
| `dddd` | 1 | declined everywhere: a fiscal-year naming mismatch |
| `icdd` | 1 | retrieval missed the evidence; the model declined instead of guessing |
| `icic`, `ccdc` | 1 + 1 | missed only at 2,000 words |
| `cccu` | 1 | no cached verdict at 4,000 words; the answer looks right |

## Causes in the main setting (RAG, 4,000 words)

There are 5 non-correct answers out of 51:

| Cause | Count | Question |
|---|---|---|
| Gold error (disputed, `evals/gold_disputes.csv`) | 2 | PayPal working capital: the gold uses a non-standard definition, and the answer computes the standard one from the balance sheet. Pfizer's remaining Upjohn costs: the answer gives both the 2019 filing's $355M and the later $70M (the filing's figure); the gold's 77.78 is an arithmetic error |
| Retrieval miss on an abbreviation | 1 | "Did Pfizer grow its **PPNE**…": the filing says "Property, plant and equipment", the balance sheet wasn't retrieved, and the model declined |
| Fiscal-year naming | 1 | Ulta "FY2023" in the gold is the year Ulta itself calls fiscal 2022; the model declined, saying FY2023 isn't in the filing |
| Unjudged | 1 | Foot Locker CEO: no cached verdict after the offline rebuild (D-018) |

**Cross-check with the gold check (D-029).** The independent review of all 150 gold answers flags all three dev questions behind these causes: 00283 and 00080 as wrong, and the Ulta question (00606) as unverifiable, since the evidence never maps FY2023 to Ulta's fiscal 2022. It also flags one gold error behind an answer judged correct: Boeing 00585, where the gold reverses the signs of the tax rates the filing reports. It is now the third entry in `gold_disputes.csv`; our answer there was already judged correct, so it changes no number on this page.

**No arithmetic, reasoning or invented-number errors** appear in this setting on dev. At 2,000 words, two more misses come from the smaller context:
- **Context budget:** PepsiCo's income-statement page didn't fit.
- **Ambiguous question:** "Best Buy stores" was read as branded stores rather than all domestic stores.

A third, Pfizer's Upjohn question, names no period, so retrieval used the 2019 10-K.

## Calibration: wrong when it answers

| Setting | Answered | Wrong when answering |
|---|---|---|
| Closed-book | 41 of 51 | **27%** (11) |
| Oracle | 50 of 51 | 4% (2, both disputed gold) |
| RAG, 2,000 words | 48 of 51 | 6% (3) |
| RAG, 4,000 words | 48 of 50 judged | **4%** (2, both disputed gold) |

Without documents, the model declines only 10 times. When it does answer, more than a quarter of its answers are wrong: misremembered or invented figures stated as fact. With retrieval, it either finds the evidence or says it can't answer. Its two "wrong" answers are the two disputed gold answers.

## What the evidence metric misses

At 4,000 words, three answers are correct without the gold evidence page in context:
- 3M's dividend record, found in other 10-Ks.
- JPMorgan's lack of a gross margin, read from its income statement.
- Pfizer's 2019 joint-venture gain, from the 2019 10-K, while the gold cites the 2021 one.

All three cite real filing pages. So `evidence_in_context` slightly understates retrieval when filings repeat each other (D-014).

## What this changes (D-025)

1. **Re-judge the disputed answers** with corrected gold (`python -m finrag.evals.adjusted`; the run is queued in D-030), and report raw and adjusted accuracy side by side (D-019). They account for both "wrong" answers in the main setting.
2. **Abbreviation-aware retrieval**, a candidate arm with its keep rule (D-026): expand finance abbreviations (PPNE → PP&E, D&A, COGS, SG&A) in the query before embedding. Tested on dev only, since no EDGAR question contains an abbreviation. **Kept:** it fixed the PPNE miss (00302) and lost none of the 8 questions it touched.
3. **Fiscal-year naming**, a candidate arm (D-026): tell the generator that a fiscal year may be named by the calendar year it ends in. Ulta-style 52-week years ending in January are common in retail. **Rejected:** Ulta 00606 was still declined, its only win was a question that also flips with no change at all, and its first run had two cut-off replies. Explicit fiscal periods on every figure are part of the next design (PRODUCT.md).
4. **The 4,000-word budget stands.** Both 2,000-word-only misses come from too little context.
5. **No generation fix is warranted yet.** With no arithmetic or reasoning errors among 51 questions, the test-split analysis has to show one first.
