## Table II: ablation (N = 100)

| Variant (N = 100) | FF↓ ours | CR↓ ours | CT s ours (converged) | FF paper | CR paper | CT paper |
|---|---|---|---|---|---|---|
| No encoder (Poisson) | 0.1973 | 0.0 | - (0/10) | 0.0038 | 37.72 | 7.8 |
| No ORCA (MARL only) | 0.0843 | 967.8 | - (0/10) | 0.0102 | 5.74 | >90 |
| IQL instead of QMIX | 0.0556 | 0.0 | - (0/10) | 0.0102 | 6.43 | >90 |
| Full model | 0.1350 | 0.0 | - (0/10) | 0.0073 | 13.52 | >90 |
| No encoder (Poisson) + handoff | 0.0864 | 0.0 | 34.3 (6/10) | - | - | - |
| Full model + handoff | 0.0005 | 0.0 | 15.7 (9/10) | - | - | - |

*10 episodes per cell, our simulator, oracle encoder; see the header of evaluate.py for setup and caveats.*
