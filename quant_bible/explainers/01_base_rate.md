# Module 1 - The base-rate reframe (precision under rarity)

**Notebook:** `01_base_rate.ipynb`

## What this module does
Reframes detector evaluation through Bayes' theorem: when true anomalies are
rare, raw accuracy is the wrong metric, and **precision is capped by the base
rate and the false-positive rate**. This belongs at the *front* of the
methodology PDF.

## Map to the Quant Bible

| Step | Bible anchor | Why it transfers |
|---|---|---|
| `precision_ceiling(prior, tpr, fpr) = P(true \| flag)` via Bayes + law of total probability | §2.1 *Bayes' Theorem*, **pp. 5-6** | Exactly the **Ebola test**: 1% prevalence, 1% FPR, 99% TPR -> only **50% precision**. The notebook reproduces this number. |
| FERA's flag rate from z>3 on Module-2 PCA residuals | §2.1 **p. 6** (the "test is actually pretty inaccurate" punchline) | A real detector's flag rate plays the role of `P(+)`. |
| Naive **calm-window** z>3 over-flags at **85%** -> threshold is broken | §2.1 (base rate vs evidence) + forward ref to Module 4 | Mirrors the librarian/farmer fallacy: a loud signal is not the same as a high posterior. |
| Robust within-sample z>3 gives a sane **1.3%** flag rate | (methodology) | The `f` we carry into the Bayesian sweep. |
| Precision surface over `(prior, fpr)`; precision = `TPR·prior / f` | §2.1 **pp. 5-6** | Shows precision collapsing in the rare-anomaly corner, and the **consistency bound** `prior ≤ f/TPR`. |

## Key numbers
- Ebola reproduction: `P(sick \| +) = 0.50` ✓.
- FERA flag rate `f = 1.3%`; consistency bound: base rate ≤ `f/TPR = 1.49%`.
- At base rate 0.5%, TPR 0.9: **expected precision ≈ 34%** - the honest headline.

## Honest precision statement (for the doc)
> Given FERA's flag rate of ~1.3% and a believed anomaly base rate of ~0.5%,
> expected precision is ~34%. As in the Ebola test, **rarity - not accuracy -
> sets the ceiling**; driving the false-positive/flag rate down is the only lever
> that lets precision survive, which is the ensemble's job (Module 6).

## Outputs
`figs/01_precision_surface.png`.
