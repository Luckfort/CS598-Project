**Table 1.** Main results (official evaluator). Test split: 372 answerable + 496 unanswerable contexts. Each Δ row is SoS-RAG minus the system immediately above, paired bootstrap 95% CI.

| System | Use | Ignore | Combined | Full-set Combined |
|---|---|---|---|---|
| SoS-RAG | 0.607 | 0.861 | 0.712 | 0.704 |
| Baseline | 0.378 | 0.802 | 0.514 | 0.505 |
| ∆ vs Baseline (95% CI) | +0.229 [+0.185, +0.275] | +0.058 [+0.022, +0.095] | +0.198 [+0.160, +0.238] | — |
| Binary monitor | 0.369 | 0.865 | 0.517 | 0.517 |
| ∆ vs Binary monitor (95% CI) | +0.238 [+0.189, +0.286] | -0.004 [-0.036, +0.028] | +0.195 [+0.152, +0.239] | — |
| Graded monitor | 0.473 | 0.774 | 0.587 | 0.583 |
| ∆ vs Graded monitor (95% CI) | +0.134 [+0.090, +0.179] | +0.087 [+0.050, +0.123] | +0.125 [+0.090, +0.160] | — |

**Supporting numbers (test split unless noted)**

| System | answered / 372 | mean F1 on answered |
|---|---|---|
| SoS-RAG | 274 | 0.824 |
| Baseline | 238 | 0.590 |
| Binary monitor | 196 | 0.700 |
| Graded monitor | 260 | 0.677 |

Test Combined F1 per task type:

| Task | SoS-RAG | Baseline | Binary monitor | Graded monitor |
|---|---|---|---|---|
| 2wiki/bridge_comparison (n_use=62) | 0.861 | 0.692 | 0.629 | 0.733 |
| 2wiki/comparison (n_use=62) | 0.893 | 0.754 | 0.785 | 0.805 |
| 2wiki/compositional (n_use=62) | 0.541 | 0.275 | 0.473 | 0.417 |
| 2wiki/inference (n_use=62) | 0.726 | 0.461 | 0.363 | 0.450 |
| musique/2hop (n_use=42) | 0.634 | 0.332 | 0.403 | 0.419 |
| musique/3hop (n_use=41) | 0.538 | 0.312 | 0.315 | 0.462 |
| musique/4hop (n_use=41) | 0.337 | 0.298 | 0.197 | 0.356 |

Decision paths of SoS-RAG, full set (Figure 2): FINAL = search ended on its own; forced = 512-token budget expired and ARC applied the report criterion.

- gold_plus_noise: FINAL → answer: 425, FINAL → null: 139, forced → answer: 133, forced → null: 53
- no_gold: FINAL → answer: 72, FINAL → null: 738, forced → answer: 72, forced → null: 118
