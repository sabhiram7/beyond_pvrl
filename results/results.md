# Results

Score = share of the 64 samples per problem that Lean verifies (strict: no `sorry`/`admit`/banned tactics, only the
three standard axioms, 60 s), averaged over problems. MiniF2F-test 244 problems, ProofNet-test 186 statements. E1
prompts (DeepSeek-Prover-V1.5 jsonl, the files PVRL evaluates on), T = 1.0, top-p 0.95, 1,024 tokens.

| model | MiniF2F | ProofNet |
|---|---|---|
| base (`STP_model_Lean_0320`) | 41.71 | 8.43 |
| PVRL | 43.14 | 9.51 |
| **ours** (hard prompts + tree-PVRL + certified forks) | **44.02** | **9.74** |

Paired bootstrap 95% CI over problems: ours vs base MiniF2F +2.31 [+1.41, +3.29], ProofNet +1.32 [+0.61, +2.09]; ours vs PVRL MiniF2F +0.88 [+0.06, +1.73], ProofNet +0.24 [-0.36, +0.79].
