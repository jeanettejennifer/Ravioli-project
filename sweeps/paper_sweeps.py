"""Shared sampling budgets, resumable Sinter collection and paper figures."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sinter
from galois import GF2

from circuits.decoder import bposd_decoder
from sweeps.bb_gadget_sweeps import get_deformed_logical


MODELS = ("code-capacity", "circuit-level")
COLORS = ("#1f77b4", "#2ca02c", "#9467bd", "#8c564b", "#bc8c00",
          "#657786", "#17a2a3", "#6285c7")


def check_product(checks, rows, expected):
    product = np.bitwise_xor.reduce(checks[list(rows)], axis=0)
    if not np.array_equal(product, expected):
        raise ValueError("Vertex outcomes do not span the requested data logical with all edges cancelled")


def checked_layout(code, basis, index, threshold):
    g = get_deformed_logical(code, basis, index, shuttling_threshold=threshold)
    if np.any((g["H_basis"] @ g["H_opposite_basis"].T) % 2):
        raise ValueError(f"{basis}{index}, threshold {threshold}: noncommuting checks")
    graph = g["auxiliary_graph_igraph"]
    cycles = g["gadget_H_opposite"][:, g["auxiliary_graph_incidence_edge_qubits"]]
    required = graph.ecount() - graph.vcount() + len(graph.components())
    rank = int(np.linalg.matrix_rank(GF2(cycles))) if cycles.size else 0
    if rank != required:
        raise ValueError(f"{basis}{index}, threshold {threshold}: cycle rank {rank}, expected {required}")
    expected = np.zeros(g["n_h_qubits"], dtype=np.uint8)
    expected[:g["n_data"]] = np.asarray(code.get_logical_ops(basis)[index])
    check_product(g["gadget_H_basis"], g["logical_observable_vertex_rows"], expected)
    return g


class PaperRun:
    def __init__(self, profile="weekend", output="paper_results", workers=None):
        if profile not in ("smoke", "weekend"):
            raise ValueError("profile must be 'smoke' or 'weekend'")
        self.profile = profile
        self.output = Path(output) / profile
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        allocation = min(available, int(os.getenv("SLURM_CPUS_PER_TASK", available)))
        self.workers = max(1, min(allocation, int(workers or (2 if profile == "smoke" else 32))))
        # Five points at half-decade intervals, as in the single-body comparison figures.
        self.ps = dict(zip(MODELS, (np.logspace(-3, -1, 5), np.logspace(-4, -2, 5))))
        if profile == "smoke":
            self.ps = {model: points[2:3] for model, points in self.ps.items()}
        self.max_errors = 250 if profile == "weekend" else 32

    def shot_cap(self, model, p):
        if self.profile == "smoke":
            return 32
        low_end = 10 ** (-2.5 if model == "code-capacity" else -3.5)
        if p <= low_end * (1 + 1e-12):
            return 1_000_000 if model == "code-capacity" else 2_000_000
        return 200_000

    def tasks(self, model, build, *, curve, **metadata):
        """One observable per task. The vacuous decoder always predicts no flip."""
        tasks = []
        for value in self.ps[model]:
            p = float(value)
            circuit = build(p)
            if circuit.num_observables != 1:
                raise ValueError(f"{curve}: expected one logical observable, got {circuit.num_observables}")
            # Use Sinter's usual decomposition/fallback, here so invalid DEMs fail
            # before sampling and we know the exact task IDs when resuming.
            try:
                dem = circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
            except ValueError:
                dem = circuit.detector_error_model(approximate_disjoint_errors=True)
            for decoder in ("vacuous", "bposd"):
                tasks.append(sinter.Task(
                    circuit=circuit, detector_error_model=dem, decoder=decoder,
                    json_metadata=dict(metadata, curve=curve, noise_model=model, p=p),
                    collection_options=sinter.CollectionOptions(max_shots=self.shot_cap(model, p)),
                ))
        return tasks

    def collect(self, name, tasks):
        ids = [t.strong_id() for t in tasks]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f"{name}: empty sweep or duplicate task")
        path = self.output / "counts" / f"{name}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"{name}: {len(tasks)} tasks, up to {self.workers} workers; checkpoint {path}", flush=True)
        stats = sinter.collect(
            tasks=tasks, num_workers=min(self.workers, len(tasks)), decoders=[],
            custom_decoders={"bposd": bposd_decoder()}, max_errors=self.max_errors,
            save_resume_filepath=path,
        )
        # A CSV may also contain older grids/round counts; never mix them into a figure.
        by_id = {s.strong_id: s for s in stats}
        current = [by_id[i] for i in ids]
        if any(s.shots <= s.discards for s in current):
            raise ValueError(f"{name}: no usable samples for one or more points")
        few = sum(s.decoder == "bposd" and s.errors < 25 for s in current)
        if few:
            print(f"{few} decoded point(s) have fewer than 25 failures; inspect counts before fitting.")
        return current

    def figure(self, fig, name):
        folder = self.output / "figures"
        folder.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(folder / f"{name}.{ext}", bbox_inches="tight", dpi=180)
        if plt.get_backend().lower() != "agg":
            plt.show()
        plt.close(fig)


def balanced_sets(body_size, *, n=8, count=4, seed=0):
    """Distinct tuples; randomly break ties among the least-used logicals."""
    rng = np.random.default_rng(seed + body_size)
    usage = np.zeros(n, dtype=int)
    result = []
    for _ in range(1000):
        order = sorted(rng.permutation(n), key=lambda i: usage[i])
        chosen = tuple(sorted(int(i) for i in order[:body_size]))
        if chosen in result:
            continue
        result.append(chosen)
        usage[list(chosen)] += 1
        if len(result) == count:
            assert np.ptp(usage) <= 1
            return result
    raise ValueError("Could not construct distinct balanced sets")


def series(stats, curve, decoder):
    points = sorted((s for s in stats if s.json_metadata["curve"] == curve and s.decoder == decoder),
                    key=lambda s: s.json_metadata["p"])
    return (np.array([s.json_metadata["p"] for s in points]),
            np.asarray([s.errors for s in points]), np.asarray([s.shots - s.discards for s in points]))


def mean_curve(stats, decoder):
    curves = dict.fromkeys(s.json_metadata["curve"] for s in stats)
    rates = []
    for curve in curves:
        ps, errors, shots = series(stats, curve, decoder)
        if rates and not np.array_equal(grid, ps):
            raise ValueError("Cannot average different physical-error grids")
        grid = ps
        rates.append(errors / shots)
    return grid, np.mean(rates, axis=0)  # Each logical counts once, regardless of shot budget.


def finish_axes(ax, ps, title):
    ax.loglog(ps, ps, "--", color="#ce2835", lw=1.3, label=r"$p_L=p$")
    ax.set(title=title, xlabel="Physical error probability", ylabel="Logical error probability")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, ncol=2)


def plot_rates(run, name, stats, title, *, averages=False):
    fig, ax = plt.subplots(figsize=(7.8, 4.9))
    for i, curve in enumerate(dict.fromkeys(s.json_metadata["curve"] for s in stats)):
        color = COLORS[i % len(COLORS)]
        for decoder in ("vacuous", "bposd"):
            raw = decoder == "vacuous"
            ps, errors, shots = series(stats, curve, decoder)
            rate = errors / shots
            label = (None if raw else curve) if averages else f"{curve} {'raw' if raw else 'decoded'}"
            ax.loglog(ps, np.where(errors, rate, np.nan), "--." if raw else "-o",
                      color=color, alpha=0.5 if raw else 0.9, ms=3,
                      label=label)
            zero = errors == 0
            if np.any(zero):
                # Exact one-sided 95% binomial upper limit, not a measured nonzero rate.
                ax.scatter(ps[zero], -np.expm1(np.log(.05) / shots[zero]), marker="v",
                           facecolors="none", edgecolors=color, s=22)
    if averages:
        for decoder, ls, label in [("vacuous", "--", "Mean raw"), ("bposd", "-", "Mean decoded")]:
            ps, rate = mean_curve(stats, decoder)
            ax.loglog(ps, np.where(rate > 0, rate, np.nan), ls, color="black", lw=2.7, label=label)
    if any(s.errors == 0 for s in stats):
        ax.plot([], [], "kv", mfc="none", ms=5, label="0 failures: 95% upper limit")
    finish_axes(ax, ps, title)
    run.figure(fig, name)


def plot_comparison(run, name, direct, gadget, title):
    fig, ax = plt.subplots(figsize=(7.8, 4.9))
    for stats, color, label in [(direct, COLORS[0], "Direct"), (gadget, COLORS[1], "Gadget")]:
        for decoder, ls, kind in [("vacuous", "--", "raw"), ("bposd", "-", "decoded")]:
            ps, rate = mean_curve(stats, decoder)
            ax.loglog(ps, np.where(rate > 0, rate, np.nan), marker="o", ms=3, ls=ls,
                      color=color, label=f"{label}, mean {kind}")
    finish_axes(ax, ps, title)
    run.figure(fig, name)
