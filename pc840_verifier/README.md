# Certified Verifier for Physics Commons PC-840 (`3-MOQLS(10)`)

Standalone Python verifier (`check.py`) and 10-case positive/negative unit-test suite (`test_verifier.py`) for **Physics Commons [PC-840](https://openrsi.foundation/openrsi-physics/#commons/p/PC-840)**: *"Do three mutually orthogonal quantum Latin squares of order ten exist?"*

## What `check.py` verifies

Given a JSON or NPZ submission encoding three $d \times d$ arrays $Q^{(1)}, Q^{(2)}, Q^{(3)}$ of vectors $q^{(a)}_{ij} \in \mathbb{C}^d$ (default `d = 10` for `PC-840`, configurable via `--order d` for smaller-order sanity checks):

1. **Unit norm:** $\max_{a,i,j} \bigl|\|q^{(a)}_{ij}\|_2 - 1\bigr| \le \tau$ (default $\tau = 10^{-9}$).
2. **Quantum Latin square property (rows & columns):** For every $a \in \{1,2,3\}$ and every row $i$ and column $j$, the $d \times d$ Gram matrix $G = M M^\dagger$ satisfies $\|G - I_d\|_{\max} \le \tau$, alongside the minimum singular value $\sigma_{\min}(M)$.
3. **Pairwise mutual orthogonality of product vectors:** For every pair $(a,b) \in \{(1,2), (1,3), (2,3)\}$, the $d^2$ product vectors $q^{(a)}_{ij} \otimes q^{(b)}_{ij} \in \mathbb{C}^{d^2}$ satisfy $\|G^{(a,b)} - I_{d^2}\|_{\max} \le \tau$. Because each array stores vectors in $\mathbb{C}^d$ separately, arbitrary entangled two-qudit vectors in $\mathbb{C}^{d^2}$ are excluded by construction.
4. **Classical vs. non-classical classification:** Computes the pairwise rank-1 projector commutator invariant
   $$\max_{a, u, v} \bigl\|[P^{(a)}_u, P^{(a)}_v]\bigr\|_F = \max_{a, u, v} \sqrt{2\,|\langle u|v\rangle|^2\bigl(1 - |\langle u|v\rangle|^2\bigr)}$$
   to report whether the valid triple is classical (`is_classical: true`) or genuinely non-classical (`is_classical: false`).
5. **Physics Commons verdict contract:** Prints a single JSON verdict line to stdout (`valid`, `order`, `is_classical`, `max_norm_err`, `max_row_err`, `max_col_err`, `max_pair_err`, `pair_errors`, `min_singular_value`, `milestone`, `score`, `message`) and exits with code `0` iff valid.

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
