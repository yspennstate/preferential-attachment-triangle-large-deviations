# Exact restricted large deviations and extremal structure for preferential-attachment triangle counts

Zenodo: [doi:10.5281/zenodo.24731091](https://doi.org/10.5281/zenodo.24731091) (all versions).

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Summary
This repository contains the LaTeX manuscript, vector figures, and standalone Python verification script (`verify.py`) establishing exact restricted large deviations, sharp extremal support, and a degree-contraction obstruction for triangle counts in sequential affine preferential attachment ($m \ge 2$, $\delta > -m$):
1. **Sharp support & $m = 2$ maximizer/stability:** $0 \le T_{N+2} \le m\lfloor m^2/4\rfloor N$, exact closed-form Gamma probability for the unique $m = 2$ maximizer, and deterministic hub-confinement stability near the maximum.
2. **Exact restricted LDP:** Speed-$N$ LDP under hub confinement $\cH_N$ with $\delta$-independent good rate $J_m$ vanishing on $[0, m^2(m-1)/4]$ due to a surviving $\Beta(a,a)$ urn environment; explicit closed-form $J_2$, minimizing types, and exact polynomial decay of $\PP_N^H(T_{N+2} = 0)$.
3. **Degree-contraction barrier:** Explicit maximum-degree-$4$ histories with identical limiting empirical degree paths yet linear triangle densities $0$ and $1$.

## Contents
- `main.tex` / [`main.pdf`](main.pdf) — self-contained manuscript.
- `figures/restricted_ldp.pdf`, `figures/structures.pdf` — vector figures.
- `verify.py` — standalone reproducible verification script (`python verify.py`, seed `1780400`, `rc=0`).
