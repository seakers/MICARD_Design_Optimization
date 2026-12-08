# MICARD — Robotic Arm Design Optimization

Multi-objective design-space exploration for modular serial robotic arms. Arms are
assembled from a catalog of interchangeable motors and tube segments, evaluated with
pluggable kinematic/manipulability metrics, and optimized with interchangeable search
strategies (random search, a custom NSGA-II genetic algorithm, and PPO). The
objectives and feasibility constraints are themselves configurable — the larger tool
driving a run can pass them in as JSON without touching code. The top feasible
Pareto-optimal designs from each run are exported as URDF/SRDF, a bill of materials, a
3D viewer, and design-space plots — all logged to a traceable session folder so a full
run can be reconstructed later.

> This README is based on a subset of the codebase (files listed at the bottom are
> still referenced but not included). Happy to refine details further once those are
> available.

## Pipeline

`main.py` runs one end-to-end session:

1. **Session** — a timestamped run folder is created for traceability (designs,
   intermediate results, plots) via `utils/session.py`.
2. **Catalog** — `utils/catalog.load_catalog()` loads a JSON list of motor/actuator
   components into a `Catalog`, dropping any missing `nominal_torque_nm`, `weight_g`,
   or `cost_usd` (configurable via `required_fields`). Optional `defaults` can backfill
   missing fields instead of dropping, and kept-but-incomplete components are tagged
   `_incomplete: True` for downstream transparency. The schema is otherwise
   unconstrained, so an SME can edit the catalog JSON without touching code.
3. **Design space + problem** — `DesignSpace` (catalog, max joints, port count) and
   `RobotArmProblem` are built once and shared across all optimizers. The problem's
   objectives and constraints come from a `ProblemConfig` (defaults reproduce the
   original mission setup; a caller can override them via `--problem-config` or by
   passing `problem_config` into `run()`).
4. **Optimizers** — Random Search, Genetic Algorithm, and PPO run through the same
   `OptimizationMethod` wrapper and `evaluate()` contract, each writing into its own
   storage bucket.
5. **Hypervolume comparison** — a combined convergence plot is exported across methods.
6. **Export** — for each method, the feasible Pareto front is recomputed, and the top
   designs are reachability-screened, saved, and exported (URDF/SRDF, BOM, viewer).

## Design representation

- `Design` (`utils/design.py`): a `base_port` plus an ordered list of `Segment`s, each
  a motor (from the catalog), joint orientation (roll/pitch/yaw), link length,
  tube diameter/wall, and material. `metrics` holds every computed quantity.
- `DesignSpace` (`utils/design_space.py`): encodes/decodes designs as a **fixed-length
  gene vector** so random search, the GA, and PPO can all operate on one shared
  representation. Layout: `[base_port, active_length, (motor_idx, orient_idx,
  link_len, tube_idx, material_idx) × max_joints]`. `decode()` only reads the first
  `active_length` slots, so unused slots act as padding for variable-length (4–7 DoF) arms.
- Each link picks its own tube size and material:
  - **Tube sizes** come from `TUBE_PRESETS` in `utils/materials.py`, ten sizes from
    20 × 1 mm to 100 × 4 mm (outer diameter × wall).
  - **Materials** come from `MATERIALS` in the same file: aluminium, steel, ABS and
    carbon fibre. `--materials` limits which ones the optimizer may choose.
  - Any material can use any size. The `yield` and `deflection` constraints reject a
    tube that is too thin for its load.
  - *To revisit:* tube sizes are hard-coded in `utils/materials.py`. They should move
    into an editable parts catalog like the motors, with which sizes each material
    comes in, cost and stock lengths, so a subject-matter expert can change them
    without editing code.

## Optimizers

All three optimizers share the same return contract — `all_des`, `all_obj`,
`all_constraints`, `pareto_front_obj`, `hypervolumes`, `num_objectives` — which is what
the hypervolume plot and export step consume, making them drop-in swappable.

| File | Approach |
|---|---|
| `optimization/random_search.py` | Uniform sampling directly from the gene space. |
| `optimization/genetic_algorithm.py` | Custom NSGA-II: fast non-dominated sort, crowding distance, and Deb constrained-dominance (feasible beats infeasible; among infeasible, lower total violation wins). No `pygad`/`pymoo` dependency. |
| `optimization/ppo_optimizer.py` | Transformer actor/critic PPO. The actor emits a full gene vector per sample, conditioned on random preference weights (weighted-sum scalarization); reward is penalized by constraint violation. `torch` is imported locally so RS/GA still run without it installed. |

## Pareto front & hypervolume (`utils/pareto.py`)

A dependency-free (no `pymoo`) replacement for the usual Pareto/HV utilities, shared
by all optimizers and the export step:

- `is_pareto_efficient(points)` — standard minimization Pareto mask.
- `normalize_objectives(all_obj, objective_min_max)` — scales objectives into
  `[0, 1]` and flips `"max"` objectives to `1 - norm` so everything is minimization
  against a unit reference point.
- `hypervolume(front_points, ref_point)` — exact hypervolume via recursive dimension
  sweep (cheap and exact at the 2–3 objectives used here; generalizes to more at
  higher cost).
- `pareto_progress(all_obj, all_constraints, objective_min_max)` — the main entry
  point: walks evaluations in order, mapping infeasible designs to the reference
  point, and returns the running Pareto front and hypervolume **history** (one value
  per NFE, carrying the last value forward when there's no improvement). This is what
  produces each optimizer's `hypervolumes` list and what `export_hypervolume_plot`
  compares across methods.

## Evaluation / metrics

Metrics are computed through a **pluggable registry** so new metrics can be added
without touching the optimizers [3]:

- `evaluation/base.py` — `@register_metric(name)` decorator; `compute_all_metrics()`
  runs every registered function and merges results into `design.metrics` [3].
- `evaluation/conditioning.py` — registers a `"conditioning"` metric that calls an
  external `micard-metrics` service (trac_ik-backed) over a Unix socket to sample
  configurations and compute manipulability (`w`, the Yoshikawa index), `k_inv`,
  `k_min`, and collision fraction [6], plus the service's torque-limited **static and
  dynamic measures**: payload capacity, whether the configured payload is held,
  joint torque utilization, gravity effort, dynamic manipulability (`w_dyn`) and
  guaranteed acceleration. The static/dynamic measures need the `<inertial>` data
  `urdf_export` writes and are only as good as the catalog's `nominal_torque_nm`
  (the URDF joint effort limit). `CONDITIONING_CONFIG` sets:
  - `objective_metric` — which per-configuration value becomes `manipulability`:
    `w`, `k_inv`, `k_min`, or the inertia-aware `w_dyn` / `acceleration_radius` [6].
  The payload, gravity, task direction and obstacles come from the problem config's scenario
  (see below), re-expressed in the frame of the mount port each design chose.

  If the service is unreachable, it degrades gracefully and returns `{}`, leaving a
  placeholder manipulability metric authoritative [6].
- `evaluation/reachability_screen.py` — a **second, higher-fidelity stage** run only
  on the final exported Pareto designs (not the whole sweep). One batched
  `/optimize_at_poses` call checks reachability + best-conditioned config against the
  problem config's pick-and-place `targets`, from the mount port the design chose.
  It reports conditioning quality
  only; reach and payload feasibility are enforced during the sweep by `targets.py`.
- `evaluation/targets.py` — registers a `"targets"` metric that runs **for every
  design**: one `/optimize_at_poses` call over the same pick-and-place targets with the
  service's `effort` objective carrying `payload_kg`, i.e. the least-torque reachable
  configuration at each target. Emits `target_reach_fraction`,
  `target_worst_utilization` (max joint torque / rated torque with the payload,
  over reachable targets), `target_payload_capacity_min` (weakest target;
  unreachable counts as 0 kg), and per-target `target_reachable` /
  `target_payload_capacity` keyed by target name. With no `targets` in the problem
  config it emits nothing and the `targets`/`payload` constraints are off. Costs roughly 0.2–1.2 s
  per design, so it dominates evaluation time on large GA budgets. A failure for one
  design while the service is up reports worst-case values, never a pass.
- `evaluation/problem.py` (`RobotArmProblem` + `ProblemConfig`) — the shared
  evaluation entry point all three optimizers call. **Objectives and constraints are
  config-driven**: they come from a `ProblemConfig` passed in at construction, with
  class-level defaults that reproduce the original mission setup. The caller (or the
  larger driving tool) supplies the config as a dict, a JSON string, or a JSON file
  path via `ProblemConfig.from_json(...)`.
  - **Objectives**: a list of `{"metric", "direction"}` entries. The default is
    `manipulability` (max), `cost` (min), `weight` (min) [9] — pulled straight out of
    `design.metrics` after `compute_all_metrics()` runs, so `conditioning.py`'s real
    `manipulability` transparently replaces any placeholder [6]. `objective_keys`,
    `objective_min_max`, and `num_objectives` are set per-instance from the config.
  - **Constraints**: a list of declarative **bound** specs, each a graded violation
    (`0.0` = satisfied, positive = distance to feasible) so GA/PPO get a feasibility
    gradient rather than a flat penalty [2]. Every constraint is a uniform
    `upper_bound` (violated when `metric > limit`) or `lower_bound` (violated when
    `metric < limit`) on a produced metric. The default set is:
    - `mass`: `upper_bound` on `weight` vs. the 50 kg launch-mass budget [2][13].
    - `yield`: `lower_bound` on `min_yield_margin` at 0 (margin below 0 means stress
      exceeded the allowable) [2][12].
    - `deflection`: `upper_bound` on `max_deflection_ratio` at the 1% limit [2][12].
    - The `yield` and `deflection` metrics come from `evaluation/structural.py`, a
      static worst-case check:
      - **Pose:** the arm is held fully outstretched at right angles to gravity, the
        pose with the largest gravity load on every link.
      - **Loads:** the problem's gravity (standard gravity if it gives none) and its
        heaviest payload at the tip.
      - **Model:** each link is a cantilever clamped at its own joint. It bends under
        its own tube weight plus the weight of the motors, tubes and payload further
        out, each at its real distance from that joint.
      - **Not modelled:** acceleration loads, twisting, and flex in the joints and
        brackets. In zero g the static load is zero, so every tube passes this check.
    - *(removed)* `reach`: the placeholder `abs_reach_m ≥ 2 m` check is superseded by
      `targets`. `abs_reach_m` is still emitted, so a config can add it back.
    - `dof`: `lower_bound` on `dof` at 1, as a flat `1.0` flag (zero-joint designs have
      no meaningful gradient) [2].
    - `targets`: `lower_bound` on `target_reach_fraction` at 1.0 — every pick-and-place
      target reachable; the violation is the fraction missed.
    - `payload`: `upper_bound` on `target_worst_utilization` at 1.0 — at every
      reachable target the most-loaded joint needs at most its rated torque to hold the
      arm plus `payload_kg` (with no `payload_kg`, just the arm). Utilization is used
      instead of payload capacity because capacity floors at 0 kg for every arm that
      can't hold itself, which leaves the optimizer no gradient. A constraint's
      `limit`/`scale` may also name `"payload_kg"` instead of a number.

    `targets` and `payload` carry `"skip_if_missing": true`: without the micard-metrics
    service they are not enforced (a warning is printed) instead of failing the run.

    > **Note:** the original single `structural` constraint has been split into two
    > uniform bound constraints, `yield` + `deflection`, so every constraint now follows
    > the same declarative scheme. The only numeric difference from the old behavior is
    > that a design violating *both* now contributes two independent (each `[0,1]`-clipped)
    > entries instead of one combined clipped entry; feasibility flipping is unchanged.
  - `evaluate(genes)` decodes the genes into a `Design`, runs `compute_all_metrics()`,
    and returns `(objectives, is_constrained, constraint_vals, metrics)` —
    `is_constrained` is `True` when total violation exceeds `feasibility_tol` [2]. The
    decoded design is cached on `self.last_design` so optimizers can save it via
    `session.save_design()`.
  - **Validation.** Objective directions and constraint types/names are checked at
    construction (fast-fail). Metric *names* are validated lazily on the first
    `evaluate()` call, against the keys metrics actually produce rather than the
    registry names from `available_metrics()` — so an objective/constraint can
    reference any produced key (e.g. `abs_reach_m`, `min_yield_margin`) or the `dof`
    design attribute, and a typo'd key raises a clear "no metric produces" error on the
    first evaluation [3][4][12].

## Problem configuration (`--problem-config`)

The objectives and constraints are defined in a JSON config. Omit it to use the
built-in defaults (which match the original mission setup); pass a file to customize.

```json
{
  "objectives": [
    {"metric": "manipulability", "direction": "max"},
    {"metric": "cost", "direction": "min"},
    {"metric": "weight", "direction": "min"}
  ],
  "constraints": [
    {"name": "mass", "type": "upper_bound", "metric": "weight",
     "limit": 50.0, "scale": 50.0, "default": 0.0, "clip": [0.0, 1.0]},
    {"name": "yield", "type": "lower_bound", "metric": "min_yield_margin",
     "limit": 0.0, "scale": 1.0, "default": 1.0, "clip": [0.0, 1.0]},
    {"name": "deflection", "type": "upper_bound", "metric": "max_deflection_ratio",
     "limit": 0.01, "scale": 1.0, "default": 0.0, "clip": [0.0, 1.0]},
    {"name": "dof", "type": "lower_bound", "metric": "dof",
     "limit": 1.0, "scale": 1.0, "default": 0.0, "graded": false},
    {"name": "targets", "type": "lower_bound", "metric": "target_reach_fraction",
     "limit": 1.0, "scale": 1.0, "default": 0.0, "clip": [0.0, 1.0],
     "skip_if_missing": true},
    {"name": "payload", "type": "upper_bound", "metric": "target_worst_utilization",
     "limit": 1.0, "scale": 50.0, "default": 0.0, "clip": [0.0, 1.0],
     "skip_if_missing": true}
  ],
  "payload_kg": 0.25,
  "gravity": [0.0, 0.0, -9.80665],
  "task_dir": [0.0, 0.0, -1.0],
  "mount_ports": [
    {"name": "port_a", "position": [-0.35, 0.0, 0.0], "rpy": [0.0, 0.0, 0.0]},
    {"name": "port_b", "position": [0.35, 0.0, 0.0], "rpy": [0.0, 0.0, 0.0], "touches": ["deck"]}
  ],
  "targets": [
    {"name": "port_a", "position": [-0.35, 0.0, 0.0], "rpy": [0.0, 0.0, 0.0]},
    {"name": "port_b", "position": [0.35, 0.0, 0.0], "rpy": [0.0, 0.0, 0.0]},
    {"name": "pickup", "position": [0.9, 0.2, 0.3], "rpy": [0.0, 0.0, 0.0], "payload_kg": 0.5}
  ],
  "obstacles": [
    {"name": "deck", "position": [0.0, 0.0, -0.025], "box": [1.4, 0.875, 0.05]}
  ],
  "feasibility_tol": 1e-9
}
```

(The scenario values above illustrate the format only; nothing in the code supplies
them. The caller defines the scenario.)

**Scenario fields** (all poses in one shared world frame, Z up — micard-design-team
builds them from a project's `environment.json`; see `evaluation/scenario.py`). There
are no built-in values: without `targets` the `targets`/`payload` constraints are off,
and without `mount_ports` the base sits at the world origin. `rpy` is fixed-axis
roll-pitch-yaw in radians (URDF's convention, = micard-env's Z·Y·X `rotation_deg`).
- `mount_ports` — `{name, position, rpy, touches?}` poses the arm's base can mount at;
  the base's +Z is the pose's +Z (the mount's outward surface normal). `touches` names
  the obstacles the base sits on, so the first link resting against that surface isn't
  a collision. The design's `base_port` gene picks one, so their count replaces
  `--n-ports`.
- `targets` — `{name, position, rpy?, payload_kg?}` target poses in **micard-env's
  work-target convention: the tool approaches along the target's −Z**, so
  `rpy: [0, 0, 0]` approaches straight down. The URDF keeps the standard `tool0` (+Z
  out of the tool), and each target is converted to the `tool0` pose that reaches it
  (a 180° turn about the target's X). `payload_kg` is what
  the arm holds at that target. A target named like the chosen mount port is skipped
  (the arm can't reach the port it's bolted to).
  *Known gap (to revisit):* micard-env payload pickup/drop-off points have no approach
  orientation, so they arrive without `rpy` and are treated as identity (straight
  down), which is not the same as "any orientation".
- `obstacles` — `{name, position, rpy?}` plus exactly one of `box: [L, W, H]` (full
  extents), `cylinder: [radius, length]` (along Z), `sphere: radius` or `mesh: <path
  the metrics service can open>` (with optional `up_axis: "y"` and `mesh_scale`,
  applied before the pose). Registered
  with micard-metrics (collision checking on), in each design's mount frame.
- `payload_kg` — default mass for targets without their own `payload_kg`;
  `--payload-kg` overrides it. The configuration-sampling conditioning stage uses the
  heaviest payload in the scenario.
- `gravity` — `[x, y, z]` in m/s²; `null` uses the service default, Earth gravity along
  −Z. `[0, 0, 0]` for orbit.
- `task_dir` — direction the task works along (e.g. the insertion axis); alpha/beta and
  the acceleration measures are taken along it. `null` leaves those out.

**Objective fields:** `metric` (any produced metric key) and `direction` (`"min"` or `"max"`).

**Constraint fields:**
- `name` — unique label, used for logging and plot columns.
- `type` — `"upper_bound"` (violated when `metric > limit`) or `"lower_bound"` (violated when `metric < limit`).
- `metric` — the produced metric key (or the `dof` design attribute) to read.
- `limit` — the threshold the metric is compared against.
- `scale` — divides the raw overrun/shortfall to normalize it (usually the budget/requirement); clamped to at least `feasibility_tol`.
- `default` — fallback value when the metric key is missing; set it to a non-violating value.
- `clip` — `[low, high]` bounds on the final graded violation (default `[0.0, 1.0]`).
- `graded` — if `false`, any violation collapses to a flat `1.0` flag (used by `dof`).

Usable metric keys (anything the registered metrics emit): `manipulability`, `manipulability_max` [9][6], `cost` [7], `weight`, `motor_mass_kg`, `link_mass_kg` [13], `abs_reach_m`, `workspace_volume_m3` [4], `struct_feasible`, `struct_mass_kg`, `max_deflection_ratio`, `min_yield_margin`, `struct_payload_kg`, `struct_gravity_mps2` [12], `power_proxy` [10], conditioning extras (`cond_w_mean`, `cond_k_inv_mean`, `cond_k_min_mean`, `cond_collision_fraction`) when the service is up [6], static/dynamic extras when the service is up (`payload_capacity_mean`/`_min`/`_max`, `holds_payload_fraction`, `worst_utilization_mean`/`_max`, `effort_mean`, `w_dyn_mean`, `acceleration_radius_mean`, `max_acceleration_mean`, `limiting_joint_most_common`, `cond_total_mass_kg`), plus the special `dof` design attribute.

## Outputs

- `outputs/urdf_export.py` — URDF + SRDF generation from a `Design`. Each link carries
  `<visual>`, `<collision>` (the same tube cylinder) and `<inertial>` (tube + motor as a
  point mass at the joint). Frames follow ROS / ROS-Industrial (REP-103, ISO 9787), as in
  the UR and Franka descriptions: `base_link` +Z up (the mount's outward normal) with the
  arm rising out of it along +Z; each link grows along its own +X; `flange` at the end of
  the last tube with +X out of it; `tool0` at the same point with +Z out (UR's
  flange→`tool0` rotation). `tool0` is the chain tip registered with micard-metrics. The
  SRDF disables collisions between adjacent links.
- `outputs/bom.py` — bill of materials export.
- `outputs/visualization.py` — 3D viewer render, per-method Pareto plot, and the
  cross-method hypervolume comparison plot [14]. The Pareto plot distinguishes three
  point classes: the feasible Pareto front (blue), feasible-but-dominated designs
  (light grey), and infeasible designs (light red) [14]. The hypervolume plot shows a
  median line with an interquartile band across runs; when only a single HV history is
  available it falls back to plotting that one run [14].
- `utils/session.py` — a `Session` creates a timestamped folder
  (`<output_root>/<session_id>/`, default `output_root="designs"`). The
  `session_id` is the start time, `YYYYmmdd_HHMMSS`. A run that starts in the same
  second under the same `output_root` gets `_2`, `_3`, … instead of sharing the
  folder. The folder has subfolders for
  every traceability artifact: `designs/` (`save_design`, below), `intermediate/`
  (`log_intermediate`, used for per-design objectives, GA/PPO training curves,
  reachability reports, and the run config — which now also records the resolved
  problem config), `prompts/` and `responses/` (`log_prompt`/`log_response`, for any
  LLM-in-the-loop steps), `outputs/` (`design_points.csv` and the plots), and `meta/`
  (auto-logged session id + creation time). Every write is timestamped and
  JSON-serialized, so a full run is reconstructable after the fact.
- Every feasible design the optimizers find is saved in its own folder,
  `designs/<design_id>/`:

  | File | Contents |
  |---|---|
  | `design.json` | the design (`Design.to_dict()`) with all its metrics; exported candidates also get their reachability report |
  | `robot.urdf`, `robot.srdf` | the arm, with `<robot name="<design_id>">`; self-contained, no meshes |
  | `bom.json`, `bom.csv` | bill of materials |
  | `viewer.html` | standalone 3D viewer |

  `design_id` is the same id as the `design_id` column of `design_points.csv`. Each
  exported candidate in `run()`'s result carries its `design_id` and a `files` map of
  these paths, relative to `session_root`.

## Running

```bash
python main.py
python main.py --json                                  # one JSON line on stdout instead of a summary
python main.py --problem-config problem_config.json    # custom objectives/constraints
```

Key parameters (see `run()` in `main.py`) [1]:

| Flag | Meaning |
|---|---|
| `--catalog-path` | Path to the component catalog JSON. |
| `--max-joints` | Max DoF an arm can have (gene vector length). |
| `--n-ports` | Mount points for the base when the problem config defines no `mount_ports` (default 1, the world origin); ignored otherwise. |
| `--materials` | Comma-separated link materials the optimizer may choose for each link (default: all in `utils/materials.py`). |
| `--payload-kg` | Payload mass at the tip; overrides the problem config's `payload_kg`. |
| `--random-evals` | NFE for random search (defaults to `ga_pop * ga_gen` for a fair comparison). |
| `--ga-pop`, `--ga-gen` | GA population size / generations (also reused as PPO `epochs`/`mini_batch_size`). |
| `--seed` | RNG seed for reproducibility. |
| `--problem-config` | Path to a JSON file defining objectives and constraints (default: the built-in mission setup). |
| `--no-random-search`, `--no-genetic-algorithm`, `--no-ppo` | Skip that method (default: all three run). |
| `--output-root` | Where the session folder is created (default: `designs`; see `Session`, above). |
| `--json` | Print `run()`'s result as one JSON line on stdout instead of a human-readable summary. |

## Extending

- **New metric**: write `fn(design) -> dict`, decorate with `@register_metric("name")`
  in a module under `evaluation/`, and it's picked up by `compute_all_metrics()`
  automatically [3]. Its output keys immediately become usable as objective/constraint
  metrics in the problem config.
- **New objective or constraint**: no code change — add an entry to the `objectives` or
  `constraints` list in a problem-config JSON. Objectives take a `metric` + `direction`;
  constraints are `upper_bound`/`lower_bound` specs on any produced metric.
- **New optimizer**: implement `run_x(problem, session=None, **kwargs)` returning the
  shared result dict, then add it to the `method_objs` list (and a corresponding
  enable/disable param) in `run()`, `main.py` [1].
- **New catalog**: any JSON catalog works as long as entries carry torque, weight, and
  cost; `load_catalog()` filters out anything missing those.

## Dependencies

- `numpy` — required everywhere.
- `torch` — only needed if the PPO optimizer is used (imported lazily).
- `micard-metrics` service (Unix socket) — optional; conditioning and reachability
  screening both degrade gracefully without it [6][11].