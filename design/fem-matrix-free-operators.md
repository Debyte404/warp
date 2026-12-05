# FEM Matrix-Free Bilinear Operators

Status: proposal (NVIDIA/warp#2359). Implementation on branch `matrix-free` (based on `main` at `0d981d2c`),
built from source with CUDA 13.4. Hardware: RTX 4060 Laptop (sm_89), float32 geometry.

## Motivation

`fem.integrate()` returns a `BsrMatrix` for bilinear forms. Iterative solvers only need
`z = alpha * A @ x + beta * y`. For higher-order and vector-valued spaces the assembled matrix
dominates setup time and memory: Q2 scalar Laplace on a 40^3 hex grid assembles a 358 MiB BSR
matrix in 110 ms.

## Proposed API

```python
A = fem.integrate(form, fields={"u": trial, "v": test}, assembly="matrix_free")
# A: warp.optim.linear.LinearOperator, same shape and block type as the "dispatch" BsrMatrix
cg(A, b, x)
```

- Bilinear forms only. `output`, `add`, `bsr_options` and `at_node`/`node_index` operators on
  test/trial fields are rejected with a `ValueError` (same restriction as `"dispatch"`).
  Energy differentiation (`differentiation=` with `fem.bind`) is rejected with `NotImplementedError`.
- `matvec(x, y, z, alpha, beta)` accepts scalar or vector arrays (flattened to scalar views),
  supports `z is y`, overwrites `z` when `beta == 0` (non-finite contents included), performs no
  allocation and no host synchronization, and is CUDA-graph capturable.
- The operator owns the quadrature-point data; changing field values or `values=` requires
  calling `integrate()` again (same contract as assembled matrices).

## Math

For a bilinear form `a(u, v) = sum_q w_q f(u_q, grad u_q, v_q, grad v_q)` that is linear in `u`
and `v`, dispatch assembly already evaluates, once per quadrature point, the coefficients

    C[test_dof, trial_dof, q, (tt, rt)] = w_q |J_q| * d^2 f / d(v Taylor dof tt) d(u Taylor dof rt)

(`local_result` in `integrate.py`; Taylor dofs are value and gradient components). Then

    (A x)_i = sum_q  W_test[i, q, tt] . C[q, tt, rt] . U[q, rt],   U[q, rt] = sum_j W_trial[j, q, rt] x_j

where `W` are basis values/gradients. Evaluating `U` first and then scattering is O(k q) per
element; forming each `(i, j)` block first is O(k^2 q).

## Architecture

```
integrate(assembly="matrix_free")
 |-- validation (bilinear only, no output/add/bsr_options, no node operators)
 |-- dispatch field wrapping (LocalTestField / LocalTrialField), unchanged
 |-- stage 1: get_integrate_bilinear_local_kernel  (existing)   -> C, kept by the operator
 '-- LinearOperator(matvec)

matvec(x, y, z, alpha, beta)
 |-- z = beta * y                     (zero_ / copy / array_axpy)
 |-- pass A  [new kernel, thread per quadrature evaluation point]
 |      U  = sum_{trial nodes j of element} W_trial[j, q] * (alpha x_j)      O(k)
 |      V  = C[q] . U                                                         O(dofs^2)
 |      write V into the linear-form layout  [qp_eval, test_taylor, test_dof]
 '-- pass B  make_linear_dispatch_kernel  (existing, node-centric gather, no atomics)
        z[i] += sum_{elements of i} sum_q W_test[i, q] . V[q]                O(k) per node-element
```

Files:

| file | change |
|---|---|
| `warp/_src/fem/field/virtual.py` | new `make_bilinear_apply_kernel(test, trial, quadrature, accumulate_dtype, kernel_options)` (pass A); no change to the bilinear dispatch kernel |
| `warp/_src/fem/integrate.py` | `"matrix_free"` strategy, validation, `_make_matrix_free_operator` (stage 1 once, pass A + existing linear dispatch kernel in `matvec`) |
| `warp/tests/fem/test_fem_integrate.py` | `test_matrix_free_assembly` |
| `asv/benchmarks/fem/integrate.py` | matvec and setup benchmarks vs `assembly="dispatch"` + `bsr_mv` |
| `docs/domain_modules/fem.rst`, `CHANGELOG.md` | user docs |

Properties: deterministic (pass A writes per quadrature point, pass B gathers per node), works
for every space, quadrature and integrand dispatch supports (scalar, vector, mixed rectangular,
cells and sides), memory = `C` + one linear-form buffer.

## Rejected alternative: apply blocks inside the bilinear dispatch kernel (negative result)

Smallest diff (commit `b51c8838`, kept on the branch as the baseline): a `matrix_free` flag on
`make_bilinear_dispatch_kernel` that multiplies each node block by `x` and atomically adds it
instead of writing a triplet. Correct (parity <= 3e-7 vs `bsr_mv`, full FEM/solver/sparse
suites green), but each matvec rebuilds every `(test node, trial node)` block: O(k^2 q).

Laplace, `bench_inrepo.py`, CUDA events:

| case | dofs | dispatch setup | mf setup | BSR MiB | mf MiB | `bsr_mv` | block-apply matvec | |
|---|---|---|---|---|---|---|---|---|
| Q1 64^3 | 274,625 | 45.6 ms | 5.2 ms | 129 | 72 | 0.487 ms | 5.572 ms | 0.09x |
| Q1 96^3 | 912,673 | 131.1 ms | 11.3 ms | 435 | 243 | 1.057 ms | 17.215 ms | 0.06x |
| Q2 32^3 | 274,625 | 58.4 ms | 2.4 ms | 183 | 30 | 0.914 ms | 21.287 ms | 0.04x |
| Q2 40^3 | 531,441 | 109.7 ms | 3.5 ms | 358 | 59 | 1.573 ms | 41.870 ms | 0.04x |

Break-even is 2-3 applications; CG needs hundreds. The slowdown grows with k (Q1 -> Q2), as the
O(k^2) term predicts. Any design that forms node blocks per matvec has this cost.

## Measured performance (branch, CUDA graph replay)

Laplace on `Grid3D`, RTX 4060 Laptop, float32 geometry, `main` built from source (CUDA 13.4).
Matvec: each operation captured in a CUDA graph (how `warp.optim.linear` solvers run it), median of
5 rounds x 200 replays. All three paths measured the same way (`recheck.py`); the block-apply baseline
from its own commit. Relative error vs a float64 product with the assembled matrix: <= 3.5e-7 everywhere.

| case | dofs | `bsr_mv` | block-apply baseline | generic two-pass | tensor-product | tensor vs `bsr_mv` |
|---|---|---|---|---|---|---|
| Q1 64^3 | 274,625 | 0.264 ms | 4.81 ms | 0.909 ms | 0.330 ms | 0.80x |
| Q1 96^3 | 912,673 | 0.878 ms | 17.01 ms | 2.741 ms | 1.120 ms | 0.78x |
| Q2 32^3 | 274,625 | 0.726 ms | 21.10 ms | 1.252 ms | 0.084-0.108 ms | 6.7-8.7x |
| Q2 40^3 | 531,441 | 1.395 ms | 41.75 ms | 2.356 ms | 0.311 ms | 4.5x |

| case | setup: dispatch -> matrix-free (tensor) | memory: BSR -> matrix-free (tensor) |
|---|---|---|
| Q1 64^3 | 38 -> 5.6 ms | 129 -> 72 MiB |
| Q1 96^3 | 140 -> 18.2 ms | 435 -> 243 MiB |
| Q2 32^3 | 63 -> 7.1 ms | 183 -> 30 MiB |
| Q2 40^3 | 129 -> 10.8 ms | 358 -> 59 MiB |

Q2 32^3 varies between runs: its quadrature data (~31 MB) is at the size of the 24 MB L2 cache, so the
result depends on what else is resident (8.7x alone, 6.7x with the assembled matrix also in memory).
Q2 40^3 is stable at 4.45-4.48x across runs. The generic path is deterministic (bitwise-repeatable);
the tensor-product path uses atomic scatter and is not.
Findings that shaped the code:
- The stored coefficient tensor is independent of the element node count (9 floats per point for scalar
  Q1 and Q2, 144 for vec3 Q2): it is indexed by value components and Taylor dofs, not nodes.
- Per-point arithmetic must use the geometry scalar type, as the dispatch kernels do. With
  `accumulate_dtype` (float64 by default) every FMA ran at the FP64 rate (1/64 of FP32 here): the
  tensor path measured 1.37 ms at Q2 40^3 before the fix, 0.31 ms after.
- Timing the Python `matvec` call with CUDA events counts GPU idle time while Python packs arguments,
  which dominates sub-0.1 ms kernels and made 32^3 look slower than 40^3. Graph replay removes it.
- Q1 loses (0.8x): per element, reading 8 points x 9 coefficients (288 B) costs about as much as the BSR
  row. Compressing coefficients for affine cells / constant coefficients is the follow-up that the
  standalone prototype (3.5x at Q1 with 24 B per element) indicates.

## Standalone prototype (reference, verified against warp.fem's matrix)

| case | kernel | ms | MiB | vs `bsr_mv` |
|---|---|---|---|---|
| Q1 96^3 | affine partial assembly, basis as kernel constants | 0.303 | 47 | 3.5x |
| Q2 32^3 | sum factorization | 0.054 (median) | 4 | 14.4x |
| Q2 40^3 | sum factorization | 0.067 (median) | 8 | 21.7x |

PTX: reading the reference basis table from memory costs ~190 global loads/thread (Q1);
as a constant it becomes immediates (221 -> 29 loads). A dense constant table at Q2 spills
(~4.4k local-memory ops/thread, 0.16x); sum factorization needs 1134 FMAs, no spills.

The branch keeps the generic two-pass application for every space and adds the tensor-product path
(`warp/_src/fem/matrix_free.py`) for `Grid3D` cells with a scalar continuous basis shared by test and
trial. The integrand is never specialized; the basis tables are derived from the space at setup and
verified against it, and the operator falls back to the generic path when verification fails.

## Follow-ups (separate PRs)

1. Fast path for affine elements: store one geometry tensor per element instead of `C` per
   quadrature point, basis tables specialized as kernel constants.
2. Sum factorization for tensor-product (Grid/Hex/Nanogrid) spaces of degree >= 2.
3. Energy differentiation (`fem.bind`) with `assembly="matrix_free"` once rebased on `main`.
4. Optional atomic-scatter variant of pass B if node gather is bandwidth-bound on large meshes.

## Validation

- Parity of `matvec` vs `assembly="dispatch"` + `bsr_mv`: scalar Q2 with variable coefficient,
  vector Q2 (`D`, `div`, mass), rectangular mixed P1/P2; CPU and CUDA.
- `alpha`/`beta` combinations, `beta = 0` with NaN-filled `z`, `z` aliasing `y`.
- CUDA graph capture of `matvec`; CG converges to the assembled-matrix solution.
- Invalid uses: linear form, `bsr_options`, wrong vector length.
- Block types compared with `wp.types.types_equal` (BsrMatrix block classes are cached per
  shape, identity depends on test order).
- Regression on `main`: `test_fem_*` (301, incl. energy differentiation), `test_linear_solvers` (109),
  `test_sparse` (137), all passing.
