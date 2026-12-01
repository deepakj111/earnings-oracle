# Error analysis: FinanceBench dev answers

Every wrong or declined answer in the dev runs that have documents (oracle and both retrieval budgets) has a cause, and every number here is reproducible. Closed-book misses are counted but not tagged:

```bash
python -m filing_analyst.evals.error_analysis fb_dev_answers
```

- **Cause tags:** [`evals/analysis/fb_dev_answers_causes.csv`](../evals/analysis/fb_dev_answers_causes.csv), one row per miss, written by the author from the question, the answer, the judge's reason and the filing. This is analysis, not a label any score depends on (D-024).
- **Output:** [`evals/results/error_analysis/fb_dev_answers.json`](../evals/results/error_analysis/fb_dev_answers.json).
- **The script refuses** to run if a miss has no cause, or if a cause is recorded for an answer that is now correct.

**Scope.** These are 51 dev questions over four settings (closed-book, oracle evidence, and retrieval at 2,000 and 4,000 words; D-018), so every figure below is a handful of cases. This analysis says where to look, not how often each failure happens in general. The test split (99 questions) gets the same analysis [below](#test-split-99-questions-run-once).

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
| RAG, 4,000 words | 49 of 51 | **4%** (2, both disputed gold) |

Without documents, the model declines only 10 times. When it does answer, more than a quarter of its answers are wrong: misremembered or invented figures stated as fact. With retrieval, it either finds the evidence or says it can't answer. Its two "wrong" answers are the two disputed gold answers.

## What the evidence metric misses

At 4,000 words, three answers are correct without the gold evidence page in context:
- 3M's dividend record, found in other 10-Ks.
- JPMorgan's lack of a gross margin, read from its income statement.
- Pfizer's 2019 joint-venture gain, from the 2019 10-K, while the gold cites the 2021 one.

All three cite real filing pages. So `evidence_in_context` slightly understates retrieval when filings repeat each other (D-014).

## What this changes (D-025)

1. **Re-judge the disputed answers** with corrected gold (`python -m filing_analyst.evals.adjusted`), and report raw and adjusted accuracy side by side (D-019). They account for both "wrong" answers in the main setting. **Done:** both turn correct when judged against the corrected gold, so retrieval at 4,000 words goes from 0.92 raw to 0.96 adjusted (DATA_AND_EVAL).
2. **Abbreviation-aware retrieval**, a candidate arm with its keep rule (D-026): expand finance abbreviations (PPNE → PP&E, D&A, COGS, SG&A) in the query before embedding. Tested on dev only, since no EDGAR question contains an abbreviation. **Kept:** it fixed the PPNE miss (00302) and lost none of the 8 questions it touched.
3. **Fiscal-year naming**, a candidate arm (D-026): tell the generator that a fiscal year may be named by the calendar year it ends in. Ulta-style 52-week years ending in January are common in retail. **Rejected:** Ulta 00606 was still declined, its only win was a question that also flips with no change at all, and its first run had two cut-off replies. Explicit fiscal periods on every figure are part of the next design (PRODUCT.md).
4. **The 4,000-word budget stands.** Both 2,000-word-only misses come from too little context.
5. **No generation fix is warranted yet.** With no arithmetic or reasoning errors among 51 questions, the test-split analysis has to show one first.

---

# Test split (99 questions), run once

The same analysis on the test split, after its one answer run with the setup frozen beforehand (D-030). Every miss in the settings with documents (oracle, retrieval at 2,000 and 4,000 words, long context) has a cause:

```bash
python -m filing_analyst.evals.error_analysis fb_test_answers
```

- **Cause tags:** [`evals/analysis/fb_test_answers_causes.csv`](../evals/analysis/fb_test_answers_causes.csv). They are written the same way as dev, from the question, the answer, the judge's reason and the gold-check flag (D-029). This is analysis; no score depends on it.
- **Output:** [`evals/results/error_analysis/fb_test_answers.json`](../evals/results/error_analysis/fb_test_answers.json).

## Causes in the main setting (retrieval, 4,000 words, abbreviation expansion)

9 of 99 answers are not correct: 5 wrong and 4 declined.

| Cause | Questions | What happened |
|---|---|---|
| Fiscal-year naming | 00521, 00605 | Ulta again. The question's "FY2023" is the year Ulta calls fiscal 2022. The model answers for fiscal 2022 and declines "FY2023", or declines outright. 00605 is declined in every setting, long context included, so retrieval isn't the cause. |
| Gold flagged by the gold check | 00790, 02419 | Every setting gives the same answer, and the gold looks wrong. CVS's PP&E is 5.6% of assets, but the gold calls it capital-intensive from its ROA. Pfizer's Upjohn separation was completed in 2020, but the gold says it is "spinning off" as of Q2 2023. Both were flagged in D-029. Neither is a filed dispute, so raw scores stand. |
| Ambiguous question | 01911, 02119 | MGM 01911: every setting declines, because MGM reports no "Adjusted EBIT" and the gold sets a negative ratio to zero. JPMorgan 02119: the "liquidation" gold uses tangible book value per share as the payout. The oracle and both retrieval settings decline it, while closed-book and long context give the gold's answer. Both were flagged in D-029. |
| Company not named | 00601 | "What drove the reduction in SG&A … in FY2023?" names no company. Over all 358 filings, retrieval can't know it means Ulta. Long context, which is given Ulta's filing, gets it right. |
| Period not named | 02416 | "This 10-K report" names no year. Retrieval picked an older Pfizer 10-K, and the answer lists that filing's acquisitions. |
| Retrieval miss | 00651 | The page comparing FY2022 with FY2023 adjusted EPS growth wasn't retrieved. The answer compares guidance updates during 2023 instead. Flagged in D-029 as a definition choice. |

**What the misses show:**
- **No arithmetic errors.** All 33 `metrics-generated` questions (fixed formulas such as DPO or the cash conversion cycle) are correct with the oracle, with 4,000-word retrieval and with long context. Where a ratio answer was wrong in another setting, it used a different definition of the ratio (the quick ratio in 00799 and 00807), not wrong arithmetic.
- **A third of the misses look like the gold's, not the system's.**
  - 3 of 9 are questions where every setting, long context included, gives the same answer, and the gold check flags the gold (00790, 02419, 01911).
  - 02119 is flagged too, but closed-book and long context give the gold's figure, so it isn't counted here.
  - 2 more come from questions that don't name the company or year (00601, 02416). An analyst's tool would ask, or show which filing it used.
- **Fiscal-year naming is the one system failure seen on both splits.** On dev, the prompt note aimed at it was rejected (D-026). In the next design, every figure carries its fiscal period and period end date (PRODUCT.md).
- **One retrieval miss in 99**, against one in 51 on dev.

## Cut-off replies

6 of 495 test answers (1.2%) stopped at the output-token limit (4,096 tokens, thinking included). Here, 3 of them are in the main setting:
- 04103 is a cash conversion cycle answer that kept listing its steps. It is judged correct, because the figure came first.
- 00601 is a decline that kept listing companies.
- 00603 is an Ulta answer.

All 6 replies are judged as returned, because a user would have seen the same cut-off text. Re-running only these on test would be choosing results after seeing them.

- **Strict reading:** with every cut-off reply counted as wrong, the main setting is 88/99 (0.89) instead of 0.91.
- **Not replayable offline:** cut-off replies are never cached (D-030), so these rows are committed as they are.
- **What it means for the next design:** a reply that hits the limit should be retried, or given a larger limit, rather than returned. The agent gets a per-question token budget, and a run reports how often it hits it.

## Compared with the other settings

From [`test_settings.json`](../evals/results/compare/test_settings.json), with paired differences against the main setting:

- **Closed-book (0.53):** retrieval is right on 40 questions closed-book misses, and wrong on 2 it gets. Closed-book is wrong on 24 of the 76 questions it answers (32%), against 5 of 95 (5%) with retrieval.
- **Oracle (0.91):** the same score. 3 questions go each way:
  - The oracle loses 00799 and 00807 to quick-ratio definitions, and 00603 to Ulta naming.
  - It wins 00521, 00651 and 02416, where retrieval has the wrong pages or the wrong year.
- **2,000 words (0.84):** 7 fewer correct and none more (p = 0.016). 5 of the 7 are declines where the income statement didn't fit, which confirms the 4,000-word budget (D-018) on questions that didn't choose it.
- **Long context (0.94):** +0.03 [−0.02, +0.08], 5 wins and 2 losses, McNemar p = 0.45.
  - **Its wins:** the two unnamed-company or unnamed-period questions (00601, 02416), where it is handed the right filing; the retrieval miss (00651); 00521; and 02119.
  - **Its losses:** 00807 and 01328, both definition choices.
  - It costs about 8x more to generate ($19.69 vs $2.33 for 99 questions), with a median latency of 12.3 s vs 7.9 s.
