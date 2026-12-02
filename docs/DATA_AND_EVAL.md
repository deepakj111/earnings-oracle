# Data and evaluation

What the system searches, which questions it is tested on, and how each result is scored. The counts come from `python -m filing_analyst.evals.corpus_stats` ([`evals/results/corpus_stats.json`](../evals/results/corpus_stats.json)). Results link to their committed run files, and the reasoning behind each choice is in [`DECISIONS.md`](DECISIONS.md).

## Two evaluation sets

| | FinanceBench (external benchmark) | EDGAR set (our own) |
|---|---|---|
| Purpose | A comparable, expert-written benchmark | Recent filings (fiscal 2023–26), exact numeric gold, held out |
| Questions | 150: the public open sample | 32 numeric, plus 16 narrative / unanswerable / false-premise |
| Gold answers | Written by finance experts | Numeric: SEC XBRL data. Narrative: model-drafted, machine-verified (D-024) |
| Split | 51 dev / 99 test, fixed (D-009) | None: nothing is tuned on it |
| Scored by | LLM judge | Exact numeric match **and** the LLM judge |

### FinanceBench

The full FinanceBench ([paper](https://arxiv.org/abs/2311.11944)) has 10,231 questions, but only a 150-question sample is public. We use all 150 (D-005).

- **Questions.** 150 questions about 32 companies and 84 filings, in three types of 50:
  - `metrics-generated`: compute a figure, e.g. "FY2018 capital expenditure for 3M"
  - `domain-relevant`: questions an analyst would ask
  - `novel-generated`: open-ended ones
- **Split.** A fixed split by question-ID hash, stratified by type: **51 dev** (17 per type) and **99 test** (33 per type). Every choice was made on dev. The test split is run once per kind of result (D-016).
- **Corpus.** The paper's full filing set, not just the 84 filings the questions use:
  - The document list has 361 rows: 360 unique filings from 40 companies (one row is duplicated).
  - It is mostly 10-Ks (269), plus 8-Ks, earnings releases, 10-Qs and annual reports.
  - **358 filings are indexed.** Two Intel 8-K PDFs are unreadable.
  - The index is **135,542 chunks** of about 256 words, and every question searches all of it, routed by company and fiscal year (D-013). That is the paper's harder "shared store" setting.

### EDGAR set

- **Corpus.** **12 10-Ks**: three years each for NVIDIA, Netflix, UnitedHealth Group and Walmart. They are fetched as HTML from SEC EDGAR, split into **989 pages**, and indexed as **3,157 chunks** (D-021).
- **Numeric questions (32).** They cover revenue and net income (8 each), plus diluted EPS, operating cash flow, revenue growth and operating margin (4 each). The gold values come straight from SEC XBRL data, from the same filing (D-020, D-021).
- **Narrative, unanswerable and false-premise questions.** 18 candidates were drafted by a model, each grounded in verbatim quotes or a checked absence pattern:
  - **All 18 pass the mechanical checks** ([`narrative_check.json`](../evals/results/edgar/narrative_check.json)).
  - **16 pass the third-model review** ([`narrative_review.json`](../evals/results/edgar/narrative_review.json)): 11 narrative, 3 unanswerable and 2 false-premise.
  - The 2 that fail are dropped, not edited:
    - 003 calls two customers "the largest", which the filing doesn't say.
    - 006 gives a date the quote doesn't contain.

### Analyst set (built for the agent, D-031, D-032)

296 questions over 111 10-Ks and 32 earnings releases from 33 companies, fiscal 2023–2026. They are split 100 dev and 196 test before any agent code exists. No question or gold answer is written by hand or by a model:

| Type | How the gold is made |
|---|---|
| single, trend, ratio, peer, screen | XBRL values as reported in a named 10-K, kept only if printed in it |
| earnings release | A figure in the 8-K Exhibit 99.1 that matches the later 10-Q's XBRL |
| unanswerable | The XBRL concepts are absent and the filing never names the line |
| false premise | The XBRL change runs the other way by 5% or more |
| narrative | An MD&A driver sentence, passed by a third-model review |

Fiscal years use each company's own naming: Target's fiscal 2024 ended February 1, 2025. SEC's own label is wrong for Salesforce's latest 10-K, and the set records it. Results come with the agent (ROADMAP steps 3–6).

## How answers are scored

**Retrieval, with no model involved.** Each question has gold evidence pages, and we measure:
- whether a retrieved chunk is on one of them (hit@k, MRR);
- the same with any page that contains the same evidence text (*evidence* metrics, D-014). Annual reports wrap 10-Ks, so the same table appears in several filings.

**Answers, in several settings** (D-018). The same generator (`gemini-3.8-flash`) runs in each:
- **closed-book:** no documents, to measure what the model already knows;
- **oracle:** the gold evidence pages, as a ceiling for generation;
- **retrieval:** the full pipeline, at a 2,000- or 4,000-word context budget;
- **long context:** the whole gold filing in the prompt. On dev it scored 0.96 against 0.94 for the final retrieval setup, with the same answers except one noisy question, at about 10x the generation cost. On test, 0.94 against 0.91: +0.03 [−0.02, +0.08], not significant, at about 8x the cost (D-030).

**The judge** (`gemini-4-argon`, `judge-v2`) labels each answer *correct*, *incorrect* or *declined*. It is checked two ways:
1. **Cross-model agreement:** κ = 0.94 on 52 dev answers (D-019).
2. **Exact XBRL scores** on every EDGAR numeric answer (D-022). On an unanswerable question, declining counts as correct.

**Disputed gold.** Three FinanceBench gold answers are disputed (Pfizer 00283: an arithmetic error; PayPal 00080: a non-standard definition; Boeing 00585: both tax-rate signs reversed, found by the gold check below). They are listed with the filing text in [`gold_disputes.csv`](../evals/gold_disputes.csv). The gold is never edited. Raw accuracy and adjusted accuracy, with the disputed answers re-judged against the corrected answer, are reported side by side (`python -m filing_analyst.evals.adjusted`):
- **Dev:**
  - retrieval at 4,000 words goes from 0.92 raw to 0.96 adjusted ([`fb_dev_answers.json`](../evals/results/adjusted/fb_dev_answers.json)), as 00080 and 00283 turn correct;
  - the oracle goes from 0.94 to 0.98;
  - 2,000 words goes from 0.88 to 0.90, where only 00080 turns;
  - closed-book is unchanged.
- **Test:** unchanged, since none of the three disputes is a test question ([`fb_test_answers.json`](../evals/results/adjusted/fb_test_answers.json)). Two test questions the gold check flags (00790, 02419) are not filed disputes, so their raw scores stand.

**Adjusted accuracy is biased upward.** The first two disputes were found by reviewing our own misses, and a gold error behind an answer we got "right" is never reviewed that way. So adjustment can only raise the score. Raw accuracy is the headline; adjusted is context. To estimate benchmark noise without that bias, a flag-only gold check reviews all 150 gold answers the same way, missed or not (`python -m filing_analyst.evals.gold_check`). It never changes a score or the gold. It flagged 34 of 150 (22.7%), including both known disputes. Most flags are about completeness, definitions or thin evidence; the filing clearly contradicts the gold in 3 (2%), one of them new: Boeing 00585, where the gold reverses the signs of the tax rates the 10-K reports. That one sits behind an answer we got right, so only a symmetric check could find it. Groups and reasons: D-029 and [`gold_check_flags.csv`](../evals/analysis/gold_check_flags.csv).

**Statistics.** Every rate has a 95% bootstrap interval, and comparisons are paired on the same questions (D-010). At 51 or 99 questions, single misses are cases, not rates. At about 90% accuracy, a 99-question interval is roughly ±6 points.

## Results so far

| Set | Setting | Result | Run |
|---|---|---|---|
| FinanceBench test (99) | Retrieval, shared index, routed | evidence hit@5 0.92, MRR@20 0.63 | [`fb_test_shared/final_routed`](../evals/results/retrieval/fb_test_shared/final_routed/summary.json) |
| FinanceBench test (99), run once | Closed-book | 0.53 correct [0.42, 0.63] | [`closed_book`](../evals/results/answers/fb_test_answers/closed_book/summary.json) |
| | Oracle | 0.91 [0.85, 0.96] | [`oracle`](../evals/results/answers/fb_test_answers/oracle/summary.json) |
| | Retrieval, 2,000 words | 0.84 [0.76, 0.91] | [`rag_w2000`](../evals/results/answers/fb_test_answers/rag_w2000/summary.json) |
| | **Retrieval, 4,000 words** (final) | **0.91** [0.85, 0.96]; 0.89 counting 3 cut-off replies as wrong | [`rag_w4000`](../evals/results/answers/fb_test_answers/rag_w4000/summary.json) |
| | Long context | 0.94 [0.89, 0.98], at about 8x the generation cost | [`full_filing`](../evals/results/answers/fb_test_answers/full_filing/summary.json) |
| FinanceBench dev (51) | Closed-book | 0.59 correct [0.45, 0.73] | [`closed_book`](../evals/results/answers/fb_dev_answers/closed_book/summary.json) |
| | Oracle | 0.94 [0.86, 1.00] | [`oracle`](../evals/results/answers/fb_dev_answers/oracle/summary.json) |
| | Retrieval, 2,000 words | 0.88 [0.78, 0.96] | [`rag_w2000`](../evals/results/answers/fb_dev_answers/rag_w2000/summary.json) |
| | Retrieval, 4,000 words | 0.92 [0.84, 0.98] | [`rag_w4000`](../evals/results/answers/fb_dev_answers/rag_w4000/summary.json) |
| EDGAR numeric (32) | Closed-book | 5/32 correct, 27 declined | [`closed_book`](../evals/results/answers/edgar_numeric_answers/closed_book/summary.json) |
| | Oracle | 32/32 | [`oracle`](../evals/results/answers/edgar_numeric_answers/oracle/summary.json) |
| | Retrieval, 4,000 words | **32/32** | [`rag_w4000`](../evals/results/answers/edgar_numeric_answers/rag_w4000/summary.json) |
| EDGAR narrative (16) | Closed-book | 4/16 correct (0/11 narrative), 12 declined | [`closed_book`](../evals/results/answers/edgar_narrative_answers/closed_book/summary.json) |
| | Oracle | 15/16 | [`oracle`](../evals/results/answers/edgar_narrative_answers/oracle/summary.json) |
| | Retrieval, 4,000 words | **16/16** | [`rag_w4000`](../evals/results/answers/edgar_narrative_answers/rag_w4000/summary.json) |

**What EDGAR numeric adds:**
- **The model doesn't know these filings.** Closed-book gets 5 of the 8 questions on the older filings (FY2024–25 headline revenue and net income) and 0 of the 24 on the newest, while retrieval gets all 32. Retrieval's value here isn't the model remembering the filings (the control planned in D-018).
- **The judge agrees with the exact XBRL score on all 96 answers.** No run produced a wrong number, though. So this shows agreement on correct answers and declines; it doesn't yet show the judge catches a wrong number.

**What EDGAR narrative adds** (16 machine-verified questions, so single cases, not rates; 16/16 still has a one-sided 95% lower bound of about 0.83):
- **Retrieval answers all 11 narrative questions; closed-book declines all 11.** This matches the numeric set: the model doesn't know these filings.
- **Retrieval beat the oracle, and the reason is the oracle, not retrieval.** Two unanswerable questions (014, 016) have no gold evidence page, since the answer is nowhere in the filing. Their oracle context is therefore empty, and with no excerpts the generator uses the closed-book prompt (summaries count these rows as `no_context`). Without a filing in front of it, the model reasoned from its training cutoff ("2025 hasn't happened yet"). On 014 the judge marked that incorrect; on 016 it counted as a decline, which scores as correct on an unanswerable question. With retrieved pages, the model said the filing doesn't report the figure, which is the gold. So on questions about absence, the oracle is not a ceiling.
- **Closed-book's 4 correct answers are not filing knowledge.** They are the 3 unanswerable questions and the Brazil false premise:
  - 015 (NVIDIA fiscal 2027 revenue): "the year hasn't ended" is also the gold's reason.
  - 014 (Netflix memberships): the model knew Netflix stopped reporting memberships in 2025, alongside the wrong claim that 2025 hasn't happened.
  - 016 (UnitedHealth guidance): declined because "the 10-K hasn't been filed", which is the wrong reason. A decline scores as correct on an unanswerable question.
  - 017 (Walmart Brazil sales): answered from general knowledge that Walmart sold its Brazil business.
- **The judge is inconsistent on a wrong-reason decline.** Three near-identical "that period hasn't happened yet" answers got three labels: correct (closed-book 014), incorrect (oracle 014) and declined (016, both settings). This affects only answers with no filing in context, never retrieval, but it shows the judge's decline label is not stable when the reasoning is wrong and the conclusion is right.
- **Retrieval put the evidence page in context for all 13 answerable and false-premise questions.** The 3 misses on that metric are the unanswerable questions. Two (014, 016) have no gold page to find. 015 has one (page 5 of NVIDIA's 10-K, a forward-looking line about fiscal 2027), and retrieval missed it. The answer was still right: fiscal 2027 hadn't ended when the 10-K was filed.

**Done on dev (2026-12-01):** the two candidate arms (abbreviation expansion kept, the fiscal-year note rejected; D-026), the thinking budget (default kept) and long context (D-030).

**Done on test (2026-12-01):** the one FinanceBench test-split answer run, with the setup frozen and committed before it ran (`fb_test_answers.toml`), and the miss analysis in [`ERROR_ANALYSIS.md`](ERROR_ANALYSIS.md).
