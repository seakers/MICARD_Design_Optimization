"""MICARD prototype orchestrator.

Runs a traceable design-space-exploration session: load catalog, build the
problem, run optimizers, then export URDF/SRDF, BOM, viewers, and a design-
space plot for the top Pareto designs [MICARD 4.0]. Mirrors the interchangeable
OptimizationMethod / storage pattern of the reference main.py [main 8], and
saves all designs + intermediate results for traceability [MICARD 5.0].
"""
import argparse
import contextlib
import csv
import json
import sys
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from utils.catalog import load_catalog
from utils.design_space import DesignSpace
from utils.materials import MATERIALS
from utils.pareto import compute_max_values, pareto_progress
from utils.session import Session
from utils.pareto import compute_max_values, pareto_progress
from evaluation.problem import RobotArmProblem, ProblemConfig
from evaluation.reachability_screen import screen_reachability
from evaluation import scenario
from optimization.random_search import run_random_search
from optimization.genetic_algorithm import run_genetic_algorithm
from optimization.ppo_optimizer import run_ppo_optimization
from outputs.urdf_export import export_urdf
from outputs.bom import export_bom
from outputs.visualization import export_viewer, export_pareto_plot, export_hypervolume_plot


_DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent / "utils" / "dynamixel_single_axis.json"


@dataclass
class OptimizationMethod:
    key: str
    name: str
    runner: Callable
    kwargs: dict


def _feasible_pareto_indices(all_obj, all_constraints, objective_min_max):
    """Feasible Pareto-optimal indices (minimization-normalized) [utils.pareto]."""
    from utils.pareto import is_pareto_efficient, normalize_objectives
    all_obj = np.asarray(all_obj, dtype=float)
    all_constraints = np.asarray(all_constraints, dtype=bool)
    feasible = np.where(~all_constraints)[0]
    if len(feasible) == 0:
        return []
    hv_obj, _ = normalize_objectives(all_obj[feasible], objective_min_max)
    mask = is_pareto_efficient(hv_obj, return_mask=True)
    return list(feasible[mask])


def _rank_by_hv_contribution(all_obj, idx, objective_min_max, max_values):
    """Order Pareto indices by exclusive hypervolume contribution, largest first."""
    from utils.pareto import normalize_objectives, hypervolume
    pts, _ = normalize_objectives(np.asarray(all_obj, dtype=float)[idx],
                                  objective_min_max, max_values)
    ref = np.ones(pts.shape[1])
    total = hypervolume(pts, ref)
    contrib = np.array([total - hypervolume(np.delete(pts, k, axis=0), ref)
                        for k in range(len(pts))])
    order = np.argsort(-contrib)
    return [idx[k] for k in order], [float(contrib[k]) for k in order]


def export_top_designs(method, results, design_space, session, problem,
                       max_values, max_designs=5):
    all_des = results["all_des"]
    all_obj = results["all_obj"]
    all_constraints = results["all_constraints"]

    pareto_idx = _feasible_pareto_indices(all_obj, all_constraints,
                                          problem.objective_min_max)
    pareto_idx, contribs = _rank_by_hv_contribution(all_obj, pareto_idx, 
                                                    problem.objective_min_max, max_values)
    if not pareto_idx:
        print(f"{method.name}: no feasible designs to export.")
        return {"design_space_plot": None, "designs": []}

    plot_path = export_pareto_plot(
        all_obj, all_constraints,
        objective_labels=list(problem.objective_keys),
        out_dir=session.dirs["outputs"],
        name=method.key,
        objective_min_max=problem.objective_min_max,
    )

    design_ids = results.get("all_design_ids") or [None] * len(all_des)
    manifest = []
    for rank, idx in enumerate(pareto_idx[:max_designs]):
        design = design_space.decode(np.asarray(all_des[idx], dtype=float))
        name = f"{method.key}_design_{rank}"
        # The optimizers save every feasible design as they go; an exported
        # candidate is always feasible, so it normally has its folder already.
        design_id = design_ids[idx] or session.save_design(design, algorithm=method.key)

        report = screen_reachability(design, session=session)
        if report:
            design.metrics.update(report)
            session.update_design_metrics(design_id, report)

        objectives = dict(zip(problem.objective_keys, (float(v) for v in all_obj[idx])))
        session.log_intermediate(f"{name}_objectives", objectives)
        # print(f"  exported {name}: {objectives}")

        manifest.append({
            "name": name,
            "rank": rank,
            "design_id": design_id,
            # Relative to session_root: designs/<design_id>/robot.urdf etc.
            "files": session.design_files(design_id),
            "objectives": objectives,
            "reachability": report or None,
            "hv_contribution": contribs[rank]
        })

    return {"design_space_plot": str(plot_path), "designs": manifest}


def write_design_points_csv(session, method_objs, storage, out_dir):
    rows = []
    for method in method_objs:
        r = storage.get(method.key)
        if r is None:
            continue
        for i, m in enumerate(r["all_metrics"]):
            rows.append({"session_id": session.session_id, "algorithm": method.key,
                         "design_id": r["all_design_ids"][i],
                         "feasible": not bool(r["all_constraints"][i]), **m})
    if not rows:
        return
    fieldnames = list(dict.fromkeys(k for row in rows for k in row))
    path = Path(out_dir) / "design_points.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _json_safe(x):
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return x


def run(catalog_path=None, max_joints=7, min_joints=4, n_ports=None, materials=None,
        random_evals=None, ga_pop=10, ga_gen=8, seed=None,
        random_search=True, genetic_algorithm=True, ppo=True,
        output_root="designs", problem_config=None, payload_kg=None, normalization=None):
    """Run one MICARD design-exploration session end to end.

    random_search/genetic_algorithm/ppo each enable or disable that method
    (default: all three run). Returns a JSON-serializable dict: session_id,
    session_root, per-method summaries (each with its exported designs),
    hypervolume_plot, normalization and warnings. payload_kg (the requirement's
    payloadKg) overrides the problem config's payload_kg. The problem config's
    mount_ports set the base_port gene's range; n_ports only applies when it
    defines none. normalization is a normalization.json (or the session folder
    holding one, or its loaded dict) whose objective scale is reused so
    hypervolumes compare across sessions.

    Every input is validated before the session folder is created, so a bad
    input leaves nothing behind.
    """

    rng = np.random.default_rng(seed)
    random_evals = ga_pop * ga_gen if random_evals is None else random_evals
    catalog_path = catalog_path or _DEFAULT_CATALOG_PATH

    # --- 1. Validate everything (no files written yet) ------------------------
    if not (random_search or genetic_algorithm or ppo):
        raise ValueError("at least one of random_search/genetic_algorithm/ppo must be enabled")
    if random_search and random_evals < 1:
        raise ValueError(f"random_evals must be >= 1, got {random_evals}")
    if (genetic_algorithm or ppo) and (ga_pop < 1 or ga_gen < 1):
        raise ValueError(f"ga_pop and ga_gen must be >= 1, got ga_pop={ga_pop}, ga_gen={ga_gen}")
    if ppo:
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            raise RuntimeError("ppo needs torch in micard-design-optimization's .venv "
                               "(pip install torch), or run with ppo disabled")

    # Load catalog generically; drop entries missing torque/weight/cost.
    catalog = load_catalog(catalog_path)

    # Build design space + problem (DesignSpace / RobotArmProblem raise on bad input).
    cfg = ProblemConfig.from_json(problem_config) if problem_config is not None else ProblemConfig()
    if payload_kg is not None:
        cfg.payload_kg = float(payload_kg)
    if cfg.mount_ports:
        if n_ports is not None and n_ports != len(cfg.mount_ports):
            print(f"note: n_ports={n_ports} ignored; the problem config defines "
                  f"{len(cfg.mount_ports)} mount_ports", file=sys.stderr)
        n_ports = len(cfg.mount_ports)
    elif n_ports is None:
        n_ports = 1   # no mount ports: the base sits at the world origin
    design_space = DesignSpace(catalog, max_joints=max_joints, min_joints=min_joints,
                               n_ports=n_ports, materials=materials)
    problem = RobotArmProblem(design_space, config=cfg)

    # Reused objective scale: must belong to the same objective list.
    fixed_scale, norm_info = None, None
    if normalization is not None:
        try:
            norm_info = (normalization if isinstance(normalization, dict)
                         else Session.load_normalization(normalization))
        except (OSError, json.JSONDecodeError) as e:
            raise ValueError(f"can't read normalization {normalization!r}: {e}") from e
        expected = [{"metric": k, "direction": d}
                    for k, d in zip(problem.objective_keys, problem.objective_min_max)]
        if norm_info.get("objectives") != expected:
            raise ValueError(f"normalization was saved for objectives "
                             f"{norm_info.get('objectives')}, but this run optimizes {expected}")
        fixed_scale = np.asarray(norm_info["max_values"], dtype=float)
        if fixed_scale.shape != (problem.num_objectives,) or np.any(fixed_scale <= 0):
            raise ValueError(f"normalization max_values must be {problem.num_objectives} "
                             f"positive numbers, got {norm_info['max_values']}")

    # The metrics-service stages read the scenario (targets, mounts, gravity,
    # payload) from evaluation.scenario.
    scenario.configure(cfg)

    fixed, norm_info = None, None
    if normalization is not None:
        norm_info = (normalization if isinstance(normalization, dict)
                     else Session.load_normalization(normalization))
        expected = [{"metric": k, "direction": d}
                    for k, d in zip(problem.objective_keys, problem.objective_min_max)]
        if norm_info["objectives"] != expected:
            raise ValueError(f"normalization was saved for objectives "
                             f"{norm_info['objectives']}, but this run optimizes {expected}")
        fixed = np.asarray(norm_info["max_values"], dtype=float)

    session = Session(root=output_root)      # moved: only once the inputs are valid
    print(f"Session: {session.session_id} (root={session.root})")

    session.log_intermediate("run_config", {
        "catalog_path": str(catalog_path), "max_joints": max_joints, "min_joints": min_joints,
        "n_ports": n_ports, "materials": list(design_space.materials),
        "random_evals": random_evals,
        "ga_pop": ga_pop, "ga_gen": ga_gen, "seed": seed,
        "random_search": random_search, "genetic_algorithm": genetic_algorithm, "ppo": ppo,
        "problem_config": cfg.as_dict(),
        "normalization_from": (None if normalization is None
                               else norm_info.get("session_id", str(normalization))),
    })

    # --- 3. Run optimizations -------------------------------------------------
    method_objs = []
    if random_search:
        method_objs.append(OptimizationMethod("random_search", "Random Search", run_random_search,
                                               {"num_exec": random_evals, "rng": rng}))
    if genetic_algorithm:
        method_objs.append(OptimizationMethod("genetic_algorithm", "Genetic Algorithm", run_genetic_algorithm,
                                               {"pop_size": ga_pop, "n_gen": ga_gen, "rng": rng}))
    if ppo:
        method_objs.append(OptimizationMethod("ppo", "PPO", run_ppo_optimization,
                                               {"epochs": ga_pop, "mini_batch_size": ga_gen, "rng": rng}))

    storage, method_summaries = {}, {}
    handoff = fixed
    for method in method_objs:
        print(f"\n=== Running {method.name} ===")
        results = method.runner(problem, session=session, max_values=handoff, **method.kwargs)
        storage[method.key] = results
        if handoff is None and method.key == "random_search":
            # Random search reaches the worst corners of the space; the later
            # methods get its scale (PPO needs one during the run for its reward).
            handoff = np.asarray(results["max_values"], dtype=float)
        # Rewritten after each method so partial results survive a later crash.
        write_design_points_csv(session, method_objs, storage, session.dirs["outputs"])

    # --- 4. One shared scale for every method's hypervolume -------------------
    if fixed_scale is not None:
        scale = fixed_scale
        source = f"reused from session {norm_info.get('session_id', normalization)}"
    else:
        scale = compute_max_values(np.vstack(
            [np.asarray(r["all_obj"], dtype=float) for r in storage.values()]))
        source = "all designs from all methods in this session"

    method_summaries = {}
    for method in method_objs:
        r = storage[method.key]
        r["pareto_front_obj"], r["hypervolumes"] = pareto_progress(
            r["all_obj"], r["all_constraints"], problem.objective_min_max, max_values=scale)
        r["max_values"] = scale   # every result now carries the shared scale
        n_valid = int(np.sum(~np.asarray(r["all_constraints"], dtype=bool)))
        final_hv = float(r["hypervolumes"][-1]) if r["hypervolumes"] else 0.0
        print(f"{method.name}: {n_valid} feasible, final hypervolume {final_hv:.4f} (shared scale)")
        method_summaries[method.key] = {
            "name": method.name,
            "num_evaluated": len(r["all_des"]),
            "num_feasible": n_valid,
            "final_hypervolume": final_hv,
        }

    norm_path = session.save_normalization(scale, problem.objective_keys,
                                           problem.objective_min_max, source)

    # Plotted after the recompute, so the curves share one scale.
    hv_plot_path = export_hypervolume_plot(storage, session.dirs["outputs"])
    print(f"Hypervolume comparison: {hv_plot_path}")

    # --- 5. Export deliverables for the top designs from each method ---------
    for method in method_objs:
        export = export_top_designs(method, storage[method.key], design_space,
                                    session, problem, max_values=scale)
        method_summaries[method.key].update(export)

    # --- 6. Warnings ----------------------------------------------------------
    warnings = []
    if problem.unenforced_constraints:
        warnings.append(f"constraints on {problem.unenforced_constraints} were NOT enforced: "
                        "the micard-metrics service didn't produce them")
    all_m = [m for r in storage.values() for m in r["all_metrics"]]
    if all_m and not any("cond_w_mean" in m for m in all_m):
        warnings.append("micard-metrics conditioning unavailable: manipulability is the "
                        "placeholder estimate, not the service's value")
    if not cfg.mount_ports and n_ports > 1:
        warnings.append(f"n_ports={n_ports} with no mount_ports defined: every port is the "
                        "world origin, so the base_port choice has no effect")
    if fixed_scale is not None:
        over = [k for k, j in zip(problem.objective_keys, range(problem.num_objectives))
                if any(np.asarray(r["all_obj"], dtype=float)[
                    ~np.asarray(r["all_constraints"], dtype=bool), j].max(initial=0.0) > scale[j]
                    for r in storage.values())]
        if over:
            warnings.append(f"feasible designs exceed the reused scale on {over}: their "
                            "hypervolume is capped at the scale's edge")

    print(f"\nDone. All artifacts under: {session.root}")
    return {
        "session_id": session.session_id,
        "session_root": str(session.root),
        "methods": method_summaries,
        "hypervolume_plot": str(hv_plot_path) if hv_plot_path else None,
        "normalization": {"max_values": [float(v) for v in scale],
                          "source": source, "file": str(norm_path)},
        "warnings": warnings,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog-path", default=None,
                        help="JSON parts catalog (default: the bundled Dynamixel catalog)")
    parser.add_argument("--max-joints", type=int, default=7)
    parser.add_argument("--min-joints", type=int, default=4)
    parser.add_argument("--n-ports", type=int, default=None,
                        help="mount points for the base when the problem config defines no "
                             "mount_ports (default 1, the world origin); ignored otherwise")
    parser.add_argument("--materials", default=None,
                        type=lambda v: [m.strip() for m in v.split(",") if m.strip()],
                        help="comma-separated link materials the optimizer may choose per "
                             f"link (default: all of {', '.join(MATERIALS)})")
    parser.add_argument("--random-evals", type=int, default=None,
                        help="default: ga_pop * ga_gen")
    parser.add_argument("--ga-pop", type=int, default=10)
    parser.add_argument("--ga-gen", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-random-search", dest="random_search", action="store_false",
                        help="skip random search (default: run it)")
    parser.add_argument("--no-genetic-algorithm", dest="genetic_algorithm", action="store_false",
                        help="skip the genetic algorithm (default: run it)")
    parser.add_argument("--no-ppo", dest="ppo", action="store_false",
                        help="skip PPO (default: run it)")
    parser.add_argument("--output-root", default="designs",
                        help="where the session folder is created (default: ./designs)")
    parser.add_argument("--json", action="store_true",
                        help="print run()'s result as one JSON line on stdout instead of "
                             "a human-readable summary")
    parser.add_argument("--problem-config", default=None,
                        help="path to a JSON file defining objectives and "
                             "constraints (default: the built-in mission setup)")
    parser.add_argument("--payload-kg", type=float, default=None,
                        help="mass the arm must carry at its tip, in kg (the requirement's "
                             "payloadKg); overrides the problem config's payload_kg")
    parser.add_argument("--normalization", default=None,
                        help="session_id of an earlier design_optimization run in this project: "
                             "reuse its objective scale so hypervolumes compare across runs "
                             "(same objectives required)")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    kwargs = vars(args)
    json_mode = kwargs.pop("json")
    try:
        if json_mode:
            with contextlib.redirect_stdout(sys.stderr):
                result = run(**kwargs)
            print(json.dumps(result))
            return
        result = run(**kwargs)
    except (ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)   # no traceback for bad inputs
        sys.exit(2)
    print(f"\nSession {result['session_id']}: {result['session_root']}")


if __name__ == "__main__":
    main()
