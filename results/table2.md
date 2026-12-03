**Table 2.** Cumulative ablation in offline trials (U, I, C = Use, Ignore, Combined F1).

| Configuration | Dev U | Dev I | Dev C | Test U | Test I | Test C |
|---|---|---|---|---|---|---|
| EGS only | 0.499 | 0.921 | 0.647 | 0.547 | 0.917 | 0.685 |
| + Complete truncated traces | 0.564 | 0.823 | 0.670 | 0.604 | 0.855 | 0.708 |
| + Report criterion | 0.563 | 0.849 | 0.677 | 0.599 | 0.865 | 0.708 |
| + Answer-form check | 0.593 | 0.849 | 0.698 | 0.619 | 0.865 | 0.722 |
| + Span rule | 0.596 | 0.849 | 0.701 | 0.617 | 0.865 | 0.720 |

**Report-criterion sensitivity** (dev Combined F1, all steps on; Results text: 0.694–0.703):

| τ | 0.01 | 0.03 | 0.1 | 0.3 | 0.5 | 1 (always report) |
|---|---|---|---|---|---|---|
| Dev C | 0.703 | 0.701 | 0.698 | 0.695 | 0.694 | 0.694 |

**AUROC of 1 − P(null)** for answerable vs. unanswerable contexts (dev, Results text: 0.884 / 0.712):

- search ended on its own: AUROC 0.884 (n_answerable=281, n_unanswerable=393)
- budget expired (forced): AUROC 0.712 (n_answerable=97, n_unanswerable=111)
