# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Sum-factorized application of matrix-free bilinear operators on tensor-product cells.

The integrand is not specialized: its quadrature-point values are the ones stored by dispatch
assembly (``local_result``). Only the evaluation of the basis is specialized. Element 0's basis
values and gradients are probed through the generic space API and factored into one-dimensional
tables; the factorization is verified against the probed values and the fast path is declined
when it does not reproduce them, so callers fall back to the generic application.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

import warp as wp
from warp._src.fem import cache
from warp._src.fem.domain import Cells, GeometryDomain
from warp._src.fem.field.virtual import LocalAdjointField, LocalTestField, LocalTrialField
from warp._src.fem.geometry import Grid3D
from warp._src.fem.quadrature import Quadrature
from warp._src.fem.types import NULL_ELEMENT_INDEX, NULL_NODE_INDEX

_FACTOR_TOLERANCE = 1.0e-5


@dataclass(frozen=True)
class TensorTables:
    """One-dimensional factorization of a tensor-product scalar basis at tensor-product quadrature points."""

    node_count_1d: int
    point_count_1d: int
    values: np.ndarray  # (point_count_1d, node_count_1d) 1D basis values
    derivatives: np.ndarray  # (point_count_1d, node_count_1d) 1D basis derivatives in reference coordinates
    gradient_scale: tuple[float, float, float]  # basis gradient = scale[axis] * reference derivative
    node_permutation: tuple[int, ...]  # tensor index (a, b, c) -> element-local node index
    point_permutation: tuple[int, ...]  # tensor index (qa, qb, qc) -> element-local quadrature point index


def _taylor_layout(field: LocalAdjointField):
    counts = field._TAYLOR_DOF_COUNTS
    offsets = field._TAYLOR_DOF_OFFSETS
    return (
        counts[LocalAdjointField.INNER_DOF],
        counts[LocalAdjointField.OUTER_DOF],
        counts[LocalAdjointField.INNER_GRAD_DOF],
        counts[LocalAdjointField.OUTER_GRAD_DOF],
        offsets[LocalAdjointField.INNER_DOF],
        offsets[LocalAdjointField.INNER_GRAD_DOF],
    )


def _is_candidate(test: LocalTestField, trial: LocalTrialField, domain: GeometryDomain) -> bool:
    if not isinstance(domain, Cells) or not isinstance(domain.geometry, Grid3D):
        return False
    if test.space != trial.space or test.space_partition != trial.space_partition:
        return False
    if test.value_dof_count != 1 or trial.value_dof_count != 1:
        return False
    for field in (test, trial):
        inner, outer, inner_grad, outer_grad, _, _ = _taylor_layout(field)
        if outer != 0 or outer_grad != 0 or inner_grad not in (0, 3) or inner + inner_grad == 0:
            return False
    return True


def _make_probe_kernel(trial: LocalTrialField, quadrature: Quadrature, domain: GeometryDomain):
    @cache.dynamic_kernel(suffix=f"{trial.name}_{quadrature.name}", kernel_options={"enable_backward": False})
    def probe_basis_kernel(
        qp_arg: quadrature.Arg,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        trial_basis_arg: trial.space.basis.BasisArg,
        trial_topo_arg: trial.space.topology.TopologyArg,
        node_indices: wp.array(dtype=int),
        point_coords: wp.array(dtype=wp.vec3),
        weights: wp.array2d(dtype=float),
        weight_gradients: wp.array2d(dtype=wp.vec3),
        counts: wp.array(dtype=int),
    ):
        element_index = domain.element_index(domain_index_arg, 0)
        if element_index == NULL_ELEMENT_INDEX:
            return

        node_count = trial.space.topology.element_node_count(domain_arg, trial_topo_arg, element_index)
        point_count = quadrature.point_count(domain_arg, qp_arg, 0, element_index)
        counts[0] = node_count
        counts[1] = point_count

        for n in range(node_count):
            node_indices[n] = trial.space.topology.element_node_index(domain_arg, trial_topo_arg, element_index, n)

        for q in range(point_count):
            coords = quadrature.point_coords(domain_arg, qp_arg, 0, element_index, q)
            qp_index = quadrature.point_index(domain_arg, qp_arg, 0, element_index, q)
            point_coords[q] = wp.vec3(float(coords[0]), float(coords[1]), float(coords[2]))
            for n in range(node_count):
                w = trial.space.basis.element_inner_weight(
                    domain_arg, trial_topo_arg, trial_basis_arg, element_index, coords, n, qp_index
                )
                g = trial.space.basis.element_inner_weight_gradient(
                    domain_arg, trial_topo_arg, trial_basis_arg, element_index, coords, n, qp_index
                )
                weights[q, n] = float(w)
                weight_gradients[q, n] = wp.vec3(float(g[0]), float(g[1]), float(g[2]))

    return probe_basis_kernel


def _lagrange_1d(nodes: np.ndarray, points: np.ndarray):
    """Values and derivatives of the Lagrange polynomials on ``nodes`` at ``points``."""
    n = nodes.size
    values = np.ones((points.size, n))
    derivatives = np.zeros((points.size, n))
    for a in range(n):
        others = [b for b in range(n) if b != a]
        denom = np.prod([nodes[a] - nodes[b] for b in others])
        values[:, a] = np.prod([points - nodes[b] for b in others], axis=0) / denom if others else 1.0
        for skip in others:
            rest = [b for b in others if b != skip]
            term = np.prod([points - nodes[b] for b in rest], axis=0) if rest else np.ones_like(points)
            derivatives[:, a] += term / denom
    return values, derivatives


def tensor_product_tables(
    test: LocalTestField,
    trial: LocalTrialField,
    quadrature: Quadrature,
    domain: GeometryDomain,
    device,
) -> TensorTables | None:
    """Factor the basis of element 0 into 1D tables, or return ``None`` if the fast path does not apply."""
    if not _is_candidate(test, trial, domain) or domain.element_count() == 0:
        return None

    max_nodes = trial.space.topology.MAX_NODES_PER_ELEMENT
    max_points = quadrature.max_points_per_element()
    if max_points is None or max_points <= 0:
        return None

    node_indices = wp.empty(max_nodes, dtype=int, device=device)
    point_coords = wp.empty(max_points, dtype=wp.vec3, device=device)
    weights = wp.empty((max_points, max_nodes), dtype=float, device=device)
    weight_gradients = wp.empty((max_points, max_nodes), dtype=wp.vec3, device=device)
    counts = wp.zeros(2, dtype=int, device=device)
    wp.launch(
        _make_probe_kernel(trial, quadrature, domain),
        dim=1,
        inputs=[
            quadrature.arg_value(device),
            domain.element_arg_value(device),
            domain.element_index_arg_value(device),
            trial.space.basis.basis_arg_value(device),
            trial.space.topology.topo_arg_value(device),
            node_indices,
            point_coords,
            weights,
            weight_gradients,
            counts,
        ],
        device=device,
    )

    node_count, point_count = (int(c) for c in counts.numpy())
    if node_count == 0 or point_count == 0:
        return None
    nodes = node_indices.numpy()[:node_count]
    coords = point_coords.numpy()[:point_count].astype(np.float64)
    w = weights.numpy()[:point_count, :node_count].astype(np.float64)
    g = weight_gradients.numpy()[:point_count, :node_count].astype(np.float64)

    # element-local node coordinates from the space's node positions
    positions = trial.space.node_positions().numpy()[nodes].astype(np.float64)
    lo = positions.min(axis=0)
    extent = positions.max(axis=0) - lo
    if np.any(extent <= 0.0):
        return None
    node_local = (positions - lo) / extent

    node_axes = [np.unique(np.round(node_local[:, d], 9)) for d in range(3)]
    point_axes = [np.unique(np.round(coords[:, d], 9)) for d in range(3)]
    p1, q1 = node_axes[0].size, point_axes[0].size
    if any(a.size != p1 for a in node_axes) or any(a.size != q1 for a in point_axes):
        return None
    if p1**3 != node_count or q1**3 != point_count:
        return None
    if any(not np.allclose(a, node_axes[0]) for a in node_axes) or any(
        not np.allclose(a, point_axes[0]) for a in point_axes
    ):
        return None

    def tensor_index(local, axes):
        idx = np.stack([np.searchsorted(axes[d], np.round(local[:, d], 9)) for d in range(3)], axis=1)
        return (idx[:, 0] * len(axes[0]) + idx[:, 1]) * len(axes[0]) + idx[:, 2]

    node_tensor = tensor_index(node_local, node_axes)
    point_tensor = tensor_index(coords, point_axes)
    if np.unique(node_tensor).size != node_count or np.unique(point_tensor).size != point_count:
        return None
    node_permutation = np.empty(node_count, dtype=int)
    node_permutation[node_tensor] = np.arange(node_count)
    point_permutation = np.empty(point_count, dtype=int)
    point_permutation[point_tensor] = np.arange(point_count)

    values_1d, derivatives_1d = _lagrange_1d(node_axes[0], point_axes[0])

    # reference tensor-product basis, in element-local (node, point) order, then verify against the probe
    ni = np.stack(np.unravel_index(node_tensor, (p1, p1, p1)), axis=1)
    qi = np.stack(np.unravel_index(point_tensor, (q1, q1, q1)), axis=1)
    bx = values_1d[qi[:, None, 0], ni[None, :, 0]]
    by = values_1d[qi[:, None, 1], ni[None, :, 1]]
    bz = values_1d[qi[:, None, 2], ni[None, :, 2]]
    dx = derivatives_1d[qi[:, None, 0], ni[None, :, 0]]
    dy = derivatives_1d[qi[:, None, 1], ni[None, :, 1]]
    dz = derivatives_1d[qi[:, None, 2], ni[None, :, 2]]
    reference_value = bx * by * bz
    reference_gradient = np.stack([dx * by * bz, bx * dy * bz, bx * by * dz], axis=-1)

    value_scale = max(np.abs(w).max(), 1.0e-30)
    if np.abs(reference_value - w).max() > _FACTOR_TOLERANCE * value_scale:
        return None

    gradient_scale = []
    for d in range(3):
        ref = reference_gradient[..., d].ravel()
        denom = float(ref @ ref)
        if denom == 0.0:
            return None
        gradient_scale.append(float(g[..., d].ravel() @ ref) / denom)
    fitted = reference_gradient * np.array(gradient_scale)
    if np.abs(fitted - g).max() > _FACTOR_TOLERANCE * max(np.abs(g).max(), 1.0e-30):
        return None

    return TensorTables(
        node_count_1d=p1,
        point_count_1d=q1,
        values=values_1d,
        derivatives=derivatives_1d,
        gradient_scale=tuple(gradient_scale),
        node_permutation=tuple(int(i) for i in node_permutation),
        point_permutation=tuple(int(i) for i in point_permutation),
    )


def make_tensor_apply_kernel(
    tables: TensorTables,
    test: LocalTestField,
    trial: LocalTrialField,
    quadrature: Quadrature,
    domain: GeometryDomain,
    accumulate_dtype: type,
):
    """Make the sum-factorized ``z += alpha * A @ x`` kernel, one thread per cell, atomic scatter."""
    P = tables.node_count_1d
    Q = tables.point_count_1d
    NP = P * P * P
    NQ = Q * Q * Q

    trial_inner, _, trial_grad, _, trial_inner_begin, trial_grad_begin = _taylor_layout(trial)
    test_inner, _, test_grad, _, test_inner_begin, test_grad_begin = _taylor_layout(test)
    TRIAL_TAYLOR = trial.TAYLOR_DOF_COUNT

    local_scalar_type = domain.geometry.scalar_type
    # Per-point arithmetic in the geometry scalar type, as in the dispatch kernels; accumulate_dtype (float64 by
    # default) would run every FMA at the FP64 rate, 1/64 of FP32 on consumer GPUs
    acc = local_scalar_type
    mat_qp = wp.types.matrix(shape=(Q, P), dtype=acc)
    vec_n = wp.types.vector(length=NP, dtype=acc)
    vec_q = wp.types.vector(length=NQ, dtype=acc)
    vec_ppq = wp.types.vector(length=P * P * Q, dtype=acc)
    vec_pqq = wp.types.vector(length=P * Q * Q, dtype=acc)
    ivec_n = wp.types.vector(length=NP, dtype=int)
    ivec_q = wp.types.vector(length=NQ, dtype=int)

    B = wp.constant(mat_qp(*tables.values.ravel().tolist()))
    D = wp.constant(mat_qp(*tables.derivatives.ravel().tolist()))
    NODE_PERM = wp.constant(ivec_n(*tables.node_permutation))
    POINT_PERM = wp.constant(ivec_q(*tables.point_permutation))
    GX = wp.constant(acc(tables.gradient_scale[0]))
    GY = wp.constant(acc(tables.gradient_scale[1]))
    GZ = wp.constant(acc(tables.gradient_scale[2]))

    key = (
        test.name,
        trial.name,
        quadrature.name,
        cache.pod_type_key(accumulate_dtype),
        P,
        Q,
        tables.gradient_scale,
        hash(tables.values.tobytes()),
        hash(tables.derivatives.tobytes()),
        tables.node_permutation,
        tables.point_permutation,
    )

    @cache.dynamic_kernel(key, kernel_options={"enable_backward": False, "max_unroll": 1 << 14})
    def tensor_apply_kernel(
        qp_arg: quadrature.Arg,
        domain_arg: domain.ElementArg,
        domain_index_arg: domain.ElementIndexArg,
        trial_partition_arg: trial.space_partition.PartitionArg,
        trial_topo_arg: trial.space.topology.TopologyArg,
        local_result: wp.array4d(dtype=local_scalar_type),
        x: wp.array(dtype=Any),
        alpha: accumulate_dtype,
        z: wp.array(dtype=Any),
    ):
        domain_element_index = wp.tid()
        alpha_local = acc(alpha)
        element_index = domain.element_index(domain_index_arg, domain_element_index)
        if element_index == NULL_ELEMENT_INDEX:
            return

        node_index = ivec_n()
        u = vec_n()
        for t in range(wp.static(NP)):
            node_index[t] = trial.space_partition.partition_node_index(
                trial_partition_arg,
                trial.space.topology.element_node_index(domain_arg, trial_topo_arg, element_index, NODE_PERM[t]),
            )
            if node_index[t] != NULL_NODE_INDEX:
                u[t] = alpha_local * acc(x[node_index[t]])

        # forward: nodes -> quadrature points, tensor index (a, b, c) and (qa, qb, qc)
        bz = vec_ppq()
        dz = vec_ppq()
        for a in range(wp.static(P)):
            for b in range(wp.static(P)):
                for qc in range(wp.static(Q)):
                    for c in range(wp.static(P)):
                        v = u[(a * P + b) * P + c]
                        bz[(a * P + b) * Q + qc] += B[qc, c] * v
                        dz[(a * P + b) * Q + qc] += D[qc, c] * v
        bb = vec_pqq()
        db = vec_pqq()
        bd = vec_pqq()
        for a in range(wp.static(P)):
            for qb in range(wp.static(Q)):
                for qc in range(wp.static(Q)):
                    for b in range(wp.static(P)):
                        s0 = bz[(a * P + b) * Q + qc]
                        s1 = dz[(a * P + b) * Q + qc]
                        bb[(a * Q + qb) * Q + qc] += B[qb, b] * s0
                        db[(a * Q + qb) * Q + qc] += D[qb, b] * s0
                        bd[(a * Q + qb) * Q + qc] += B[qb, b] * s1

        fv = vec_q()
        fx = vec_q()
        fy = vec_q()
        fz = vec_q()
        for qa in range(wp.static(Q)):
            for qb in range(wp.static(Q)):
                for qc in range(wp.static(Q)):
                    tq = (qa * Q + qb) * Q + qc
                    uv = acc(0.0)
                    gx = acc(0.0)
                    gy = acc(0.0)
                    gz = acc(0.0)
                    for a in range(wp.static(P)):
                        k = (a * Q + qb) * Q + qc
                        if wp.static(trial_inner != 0):
                            uv += B[qa, a] * bb[k]
                        if wp.static(trial_grad != 0):
                            gx += D[qa, a] * bb[k]
                            gy += B[qa, a] * db[k]
                            gz += B[qa, a] * bd[k]

                    qp_eval_index = quadrature.point_evaluation_index(
                        domain_arg, qp_arg, domain_element_index, element_index, POINT_PERM[tq]
                    )
                    trial_taylor = wp.vector(dtype=acc, length=TRIAL_TAYLOR)
                    if wp.static(trial_inner != 0):
                        trial_taylor[trial_inner_begin] = uv
                    if wp.static(trial_grad != 0):
                        trial_taylor[trial_grad_begin + 0] = GX * gx
                        trial_taylor[trial_grad_begin + 1] = GY * gy
                        trial_taylor[trial_grad_begin + 2] = GZ * gz

                    if wp.static(test_inner != 0):
                        s = acc(0.0)
                        for rt in range(wp.static(TRIAL_TAYLOR)):
                            s += acc(local_result[0, 0, qp_eval_index, test_inner_begin * TRIAL_TAYLOR + rt]) * trial_taylor[rt]
                        fv[tq] = s
                    if wp.static(test_grad != 0):
                        sx = acc(0.0)
                        sy = acc(0.0)
                        sz = acc(0.0)
                        for rt in range(wp.static(TRIAL_TAYLOR)):
                            sx += acc(local_result[0, 0, qp_eval_index, (test_grad_begin + 0) * TRIAL_TAYLOR + rt]) * trial_taylor[rt]
                            sy += acc(local_result[0, 0, qp_eval_index, (test_grad_begin + 1) * TRIAL_TAYLOR + rt]) * trial_taylor[rt]
                            sz += acc(local_result[0, 0, qp_eval_index, (test_grad_begin + 2) * TRIAL_TAYLOR + rt]) * trial_taylor[rt]
                        fx[tq] = GX * sx
                        fy[tq] = GY * sy
                        fz[tq] = GZ * sz

        # transpose: quadrature points -> nodes
        tv = vec_pqq()
        ty = vec_pqq()
        tz = vec_pqq()
        for a in range(wp.static(P)):
            for qb in range(wp.static(Q)):
                for qc in range(wp.static(Q)):
                    k = (a * Q + qb) * Q + qc
                    for qa in range(wp.static(Q)):
                        tq = (qa * Q + qb) * Q + qc
                        tv[k] += B[qa, a] * fv[tq] + D[qa, a] * fx[tq]
                        ty[k] += B[qa, a] * fy[tq]
                        tz[k] += B[qa, a] * fz[tq]
        pv = vec_ppq()
        pz = vec_ppq()
        for a in range(wp.static(P)):
            for b in range(wp.static(P)):
                for qc in range(wp.static(Q)):
                    k = (a * P + b) * Q + qc
                    for qb in range(wp.static(Q)):
                        kk = (a * Q + qb) * Q + qc
                        pv[k] += B[qb, b] * tv[kk] + D[qb, b] * ty[kk]
                        pz[k] += B[qb, b] * tz[kk]
        for a in range(wp.static(P)):
            for b in range(wp.static(P)):
                for c in range(wp.static(P)):
                    t = (a * P + b) * P + c
                    if node_index[t] != NULL_NODE_INDEX:
                        s = acc(0.0)
                        for qc in range(wp.static(Q)):
                            k = (a * P + b) * Q + qc
                            s += B[qc, c] * pv[k] + D[qc, c] * pz[k]
                        wp.atomic_add(z, node_index[t], z.dtype(s))

    return tensor_apply_kernel
