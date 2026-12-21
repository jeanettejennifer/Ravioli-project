from types import SimpleNamespace

import numpy as np
from galois import GF2
from qldpc import codes
from qldpc.objects import Pauli
from sympy.abc import x, y

from deformation import deform_triangular as tri
from deformation.deform import deform_code_for_logical


def rank(rows):
    return int(np.linalg.matrix_rank(GF2(rows)))


def edge_template(pairs):
    vertices = sorted({v for pair in pairs for v in pair})
    return SimpleNamespace(
        n_h_qubits=len(pairs), edge_qubit_to_vertices=dict(enumerate(pairs)),
        edge_qubits=list(range(len(pairs))), vertex_check_qubits=vertices,
        vertex_qubit_to_site={}, coords={v: (v, 0) for v in vertices},
    )


def test_parallel_edges_and_disconnected_tree():
    template = edge_template([(0, 1), (1, 2), (2, 0), (0, 1), (0, 1), (3, 4)])
    rows, _ = tri.compile_recompute_cycle_basis_from_fixed_edges(template.edge_qubits, template)
    assert {tuple(np.flatnonzero(row)) for row in rows} == {(0, 3), (3, 4), (1, 2, 4)}
    assert rank(rows) == 3


def test_split_chord_through_an_existing_vertex():
    # An octagon with a leaf at vertex 8. The split adds 0--8--4: two new
    # edges, but no new vertices. Its two children alone miss a third cycle.
    template = edge_template([(v, (v + 1) % 8) for v in range(8)] + [(2, 8), (0, 8), (8, 4)])
    used = list(range(9))
    vertices = {v: v for v in template.vertex_check_qubits}
    checks = np.zeros((len(vertices), template.n_h_qubits), dtype=np.uint8)
    for q in used:
        checks[list(template.edge_qubit_to_vertices[q]), q] = 1
    _, sources = tri.compile_recompute_cycle_basis_from_fixed_edges(used, template)
    _, children, sources, used = tri.compile_split_floor_cycle_supports(
        checks, sources, used, template, vertices, template.n_h_qubits, max_cycle_weight=6,
    )
    assert len(used) == 11 and rank(children) == 2
    graph_data = tri.compile_fixed_auxiliary_graph_data(used, template)
    rows, sources = tri.compile_finalize_split_cycles(children, sources, graph_data, template)
    assert len(rows) == len(sources) == rank(rows) == 3
    assert not np.any((graph_data["auxiliary_graph_incidence_matrix"] @ rows.T) % 2)


def test_gross_z4_threshold_two():
    code = codes.BBCode({x: 12, y: 6}, x**3 + y + y**2, y**3 + x + x**2)
    logicals = np.asarray(code.get_logical_ops(Pauli.Z), dtype=np.uint8)
    k, n = logicals.shape
    abstract = deform_code_for_logical(code.matrix, Pauli.Z, logicals[4])
    g = tri.deform_logical_to_tri_lattice(abstract, Pauli.Z, shuttling_threshold=2)
    graph = g["auxiliary_graph_igraph"]
    edges = g["auxiliary_graph_incidence_edge_qubits"]
    assert graph.es["qubit"] == edges
    cycles = g["gadget_H_opposite"]
    on_edges = cycles[:, edges]
    assert np.count_nonzero(cycles) == np.count_nonzero(on_edges)
    assert not np.any((g["auxiliary_graph_incidence_matrix"] @ on_edges.T) % 2)
    assert len(cycles) == rank(on_edges) == graph.ecount() - graph.vcount() + len(graph.components())

    floor = set(g["floor_edge_qubits_used"])
    shuttles = set(g["shuttling_edge_qubits"])
    endpoints = g["edge_qubit_to_vertex_qubits"]
    pairs = {frozenset((f, s)) for f in floor for s in shuttles if set(endpoints[f]) == set(endpoints[s])}
    rows = {frozenset(np.flatnonzero(row)): i for i, row in enumerate(cycles)}
    assert pairs and pairs <= rows.keys()
    assert all(g["cycle_row_to_check_qubit"][rows[pair]] in g["shuttling_cycle_check_qubits"] for pair in pairs)

    hz, hx = g["H_basis"], g["H_opposite_basis"]
    assert not np.any((hz @ hx.T) % 2)
    target = np.zeros(hz.shape[1], dtype=np.uint8)
    target[:n] = logicals[4]
    measured = g["gadget_H_basis"][g["logical_observable_vertex_rows"]]
    np.testing.assert_array_equal(np.bitwise_xor.reduce(measured, axis=0), target)
    active = list(range(n)) + edges
    holes = np.setdiff1d(np.arange(hz.shape[1]), active)
    assert not hx[:, holes].any() and not hz[:, holes].any()
    assert len(active) - rank(hz[:, active]) - rank(hx[:, active]) == k - 1 == 11
