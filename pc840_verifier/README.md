# Exact $\mathbb{Q}(i)$ Verifier for Physics Commons PC-840 (`3-MOQLS(10)`)

Standalone exact-arithmetic Python verifier (`check.py`, pure stdlib `fractions.Fraction`, zero NumPy/float acceptance) and 15-case test suite (`test_verifier.py`) for **Physics Commons [PC-840](https://openrsi.foundation/openrsi-physics/#commons/p/PC-840)**: *"Do three mutually orthogonal quantum Latin squares of order ten exist?"*

## What `check.py` verifies (exact over $\mathbb{Q}(i)$)

Given an exact JSON submission encoding three $d \times d$ arrays $Q^{(1)}, Q^{(2)}, Q^{(3)}$ of vectors $q^{(a)}_{ij} \in \mathbb{Q}(i)^d$ (default `d = 10` for `PC-840`, configurable via `--order d` for smaller-order tests):

1. **Exact unit norm:** $\langle q^{(a)}_{ij} \mid q^{(a)}_{ij}\rangle = 1$ identically over $\mathbb{Q}(i)$ for every $(a, i, j)$.
2. **Exact quantum Latin square property (rows & columns):** $\langle q^{(a)}_{i,j} \mid q^{(a)}_{i,j'}\rangle = \delta_{j,j'}$ and $\langle q^{(a)}_{i,j} \mid q^{(a)}_{i',j}\rangle = \delta_{i,i'}$ identically over $\mathbb{Q}(i)$.
3. **Exact pairwise mutual orthogonality of product vectors:** For every pair $(a,b) \in \{(1,2), (1,3), (2,3)\}$ and all distinct cells $(i,j) \neq (i',j')$,
   $$\langle q^{(a)}_{ij} \mid q^{(a)}_{i'j'}\rangle \cdot \langle q^{(b)}_{ij} \mid q^{(b)}_{i'j'}\rangle = 0$$
   identically over $\mathbb{Q}(i)$. Arbitrary entangled two-qudit vectors in $\mathbb{C}^{d^2}$ are excluded by construction.
4. **Strict input validation:** Rejects uncertified floating-point scalars, `.npz` float arrays, JSON `NaN`/`Infinity`, nested lists/dicts (e.g. `[[1, 999], [0, 888]]`), extra dict keys, and non-integer `order` values (`bool`, `float`, `str`).
5. **Exact non-classicality classification (zero hardcoded floor):** Computes the exact normalized rank-1 projector commutator invariant
   $$\|[P_u, P_v]\|_F^2 = 2 r (1 - r), \qquad r = \frac{|\langle u \mid v\rangle|^2}{\|u\|^2 \|v\|^2} \in \mathbb{Q} \cap [0, 1]$$
   and classifies `is_classical = (max_comm_sq == 0)` exactly (guarded against unnormalized vectors if called directly), so arbitrarily small rational overlap angles (e.g. $k = 10^8$, $\|[P_u, P_v]\|_F \approx 2.83 \times 10^{-8}$) are classified accurately.

## Reproduction

```bash
python3 -I test_verifier.py
python3 -I check.py path/to/submission.json --order 10
```

## Sources

- [PC-840 problem page](https://openrsi.foundation/openrsi-physics/#commons/p/PC-840) and [Proposal #82](https://github.com/OpenRSI-Foundation/physics-commons/issues/82)
- Han et al. (2025), *The existence of non-classical orthogonal quantum Latin squares* ([arXiv:2507.20154](https://arxiv.org/abs/2507.20154))
- Goyeneche et al. (2018), *Entanglement and quantum combinatorial designs* ([arXiv:1708.05946](https://arxiv.org/abs/1708.05946))
- *Large sets of mutually orthogonal quantum Latin squares* ([arXiv:2607.12933](https://arxiv.org/abs/2607.12933))
