# MICARD — Robotic Arm Design Optimization

Multi-objective design-space exploration for modular serial robotic arms. Arms are
assembled from a catalog of interchangeable motors and tube segments, evaluated with
pluggable kinematic, structural and manipulability metrics, and optimized with
interchangeable search strategies: random search, a custom NSGA-II genetic algorithm,
and PPO. The objectives and feasibility constraints are configurable: the larger tool
driving a run can pass them in as JSON without touching code.

Every method's hypervolume is computed on one shared objective scale. That scale is
saved with the session and can be reused, so runs can be compared. The top feasible
Pareto-optimal designs from each run are exported as URDF/SRDF, a bill of materials,
a 3D viewer and design-space plots. Everything is logged to a traceable session
folder, so a full run can be reconstructed later.

## Pipeline

`main.py` runs one end-to-end session:

1. **Catalog**: `utils/catalog.load_catalog()` loads a JSON list of motor/actuator
   components into a `Catalog`. It drops any entry missing `nominal_torque_nm`,
   `weight_g` or `cost_usd` (configurable via `required_fields`). Optional `defaults`
   can fill in missing fields instead of dropping the entry, and kept-but-incomplete
   components are tagged `_incomplete: True` so downstream steps can see it. The schema
   is otherwise unconstrained, so a subject-matter expert can edit the catalog JSON
   without touching code.
2. **Design space + problem**: `DesignSpace` (catalog, joint range, port count) and
   `RobotArmProblem` are built once and shared by all optimizers. The problem's
   objectives and constraints come from a `ProblemConfig`. Its defaults reproduce the
   original mission setup; a caller can override them with `--problem-config` or by
   passing `problem_config` into `run()`.
3. **Validation**: everything is checked **before** anything is written: the design
   space, the problem config, a reused normalization (`--normalization`) and, when PPO
   is enabled, whether `torch` is installed. A bad input stops the run with a single
   `error: ...` line and no empty session folder.
4. **Session**: a timestamped run folder is created via `utils/session.py`. It holds
   the designs, intermediate results and plots.
5. **Optimizers**: Random Search, Genetic Algorithm and PPO run through the same
   `OptimizationMethod` wrapper and `evaluate()` contract, and each writes into its own
   storage bucket. Random search runs first when enabled, and its objective scale is
   handed to the later methods.
6. **Shared normalization**: every method's hypervolume history is recomputed on one
   objective scale, which is saved as `normalization.json` (see
   [Objective normalization](#objective-normalization-normalizationjson)).
7. **Hypervolume comparison**: a combined convergence plot is exported across methods.
8. **Export**: for each method, the feasible Pareto front is recomputed and ranked by
   each design's hypervolume contribution. The top designs are reachability-screened
   and exported (URDF/SRDF, BOM, viewer).
9. **Result**: a JSON-serializable summary, including `warnings` for anything that
   makes the results less trustworthy.

## Design representation

- `Design` (`utils/design.py`): a `base_port` plus an ordered list of `Segment`s. Each
  segment has a motor (from the catalog), a joint orientation (roll/pitch/yaw), a link
  length, a tube diameter and wall thickness, and a material. `metrics` holds every
  computed quantity.
- `DesignSpace` (`utils/design_space.py`): encodes and decodes designs as a
  **fixed-length gene vector**, so random search, the GA and PPO all work on one shared
  representation. Layout: `[base_port, active_length, (motor_idx, orient_idx,
  link_len, tube_idx, material_idx) × max_joints]`. `active_length` ranges over
  `min_joints..max_joints` (default 4..8 from `main.py`; set with `--min-joints` and
  `--max-joints`). `decode()` only reads the first `active_length` slots, so unused
  slots act as padding for variable-length arms.
- `DesignSpace` validates its inputs when it is constructed and raises a `ValueError`
  when no design is possible: `min_joints < 1`, `max_joints < min_joints`,
  `n_ports < 1`, or an empty catalog (every entry dropped by `load_catalog`).
- Each link picks its own tube size and material:
  - **Tube sizes** come from `TUBE_PRESETS` in `utils/materials.py`: ten sizes from
    20 × 1 mm to 100 × 4 mm (outer diameter × wall).
  - **Materials** come from `MATERIALS` in the same file: aluminium, steel, ABS and
    carbon fibre. `--materials` limits which ones the optimizer may choose.
  - Any material can use any size. The `yield` and `deflection` constraints reject a
    tube that is too thin for its load.

## Optimizers

All three optimizers accept `max_values=None` (the objective scale; see
[Objective normalization](#objective-normalization-normalizationjson)) and share the
same return contract: `all_des`, `all_obj`, `all_constraints`, `all_constraint_vals`,
`all_metrics`, `all_design_ids`, `pareto_front_obj`, `hypervolumes`,
`num_objectives`, `max_values`. The hypervolume plot and the export step consume this
contract, so the optimizers are drop-in swappable. `all_obj` always holds the **raw**
objective values, never penalized ones.

| File | Approach |
|---|---|
| `optimization/random_search.py` | Uniform sampling directly from the gene space. Runs first when enabled; its objective scale is handed to the later methods. |
| `optimization/genetic_algorithm.py` | Custom NSGA-II: fast non-dominated sort, crowding distance for the last front that only partly fits, and Deb constrained dominance. A feasible design beats an infeasible one; among infeasible designs, lower total violation wins. Infeasible designs are ranked by violation alone, which gives the GA a gradient toward feasibility without changing their objective values. Parents are chosen by binary tournament on rank. No `pygad`/`pymoo` dependency. |
| `optimization/ppo_optimizer.py` | Transformer-actor PPO (see below). `torch` is imported locally, so random search and the GA still run without it installed. |

### PPO details

- **Policy.** The actor (`optimization/ppo_architecture.py`) emits a full gene vector
  per sample, with one output head per gene: a categorical distribution for discrete
  genes, and a Beta distribution scaled to the range for continuous ones. It is
  conditioned on a random preference weight vector (summing to 1), which is broadcast
  to every gene token.
- **Reward.**
  - Feasible design: the weighted sum of normalized objectives, in `[0, 1]` (`"min"`
    objectives flipped to `1 - norm`).
  - Infeasible design: `-1 - constraint_penalty × total_violation`. This is always
    below every feasible design, and still graded, so a design closer to feasible
    scores higher.
  - `total_violation` is the same sum `RobotArmProblem` uses for its feasibility check.
- **Reward scale.** The `max_values` handed in (random search's, when it ran first).
  Otherwise it is derived from the first batch and logged as
  `intermediate/ppo_reward_scale_*.json`.
- **Baseline.** The batch-mean reward. The problem has a single step and the only state
  is the weight vector, so no critic is used: a critic that scores the sampled design
  would bias the gradient. `Critic` in `ppo_architecture.py` is currently unused.
- **Update.** PPO-clipped objective with a target-KL early stop. Dropout is off
  (`actor.eval()`), so sampling-time and update-time log-probs come from the same
  policy. An epoch whose rewards are all identical skips the update.
- **Parameters** (`learning_rate`, `clip_ratio`, `target_kl`, `update_iterations`,
  `constraint_penalty`): a partial `params` dict overrides only the keys it names.
- **Reproducibility.** `torch` is seeded from `--seed` (exactly reproducible on CPU;
  GPU runs may differ slightly).
- **Training curves** (`intermediate/ppo_training_curves_*.json`): `actor_loss`, `kl`,
  `avg_reward`, `feasible_fraction`, `update_iterations_run`, `reward_scale`. There is
  no `critic_loss`.
- `ga_pop` and `ga_gen` are reused as PPO's `epochs` and `mini_batch_size`. Both must
  be at least 1.

## Pareto front & hypervolume (`utils/pareto.py`)

A dependency-free (no `pymoo`) set of Pareto and hypervolume utilities, shared by all
optimizers and the export step:

- `is_pareto_efficient(points)`: standard minimization Pareto mask. An exact duplicate
  of an earlier point is not marked efficient.
- `compute_max_values(all_obj)`: per-objective scale from **every** design given
  (feasible or not), `max × 1.1 + 1e-6`. Non-finite values are ignored. Assumes
  objectives are `>= 0`.
- `normalize_objectives(all_obj, objective_min_max, max_values=None)`: divides by
  `max_values`, flips `"max"` objectives to `1 - norm`, and clips at 0. Everything is
  then minimization against a unit reference point, and a design that exceeds a fixed
  scale can't push hypervolume above 1.
- `hypervolume(front_points, ref_point)`: exact hypervolume. 2 objectives use a sorted
  staircase sweep, 3 objectives an incremental dimension sweep (ties handled), and 4+
  objectives a recursive slab sweep (exact, but the cost grows quickly).
- `pareto_progress(all_obj, all_constraints, objective_min_max, max_values=None)`: the
  main entry point. It walks the evaluations in order, maps infeasible designs to the
  reference point (so they never add hypervolume), and returns the running Pareto front
  and hypervolume **history**: one value per evaluation (NFE), carrying the last value
  forward when nothing improves. With no `max_values` it uses `compute_max_values` over
  all designs. When a feasible design exceeds the given scale, it prints a warning to
  stderr.

## Objective normalization (`normalization.json`)

Hypervolume depends on the objective scale (`max_values`), so curves are only
comparable when they share a scale.

**Within a session:**
1. Random search runs first (when enabled) and computes its scale from all of its
   designs. It usually reaches the worst corners of the design space.
2. That scale is handed to the GA and PPO. PPO needs one during the run for its reward.
3. After all methods finish, `main.py` recomputes every method's hypervolume history
   on **one** scale: either `compute_max_values` over every design from every method,
   or the reused scale (below). The `final_hypervolume` values, the comparison plot
   and the export ranking all use this shared scale.

**Saved scale.** Every session writes `<session_root>/normalization.json`
(values below are illustrative):

```json
{
  "session_id": "20261215_105448",
  "created": "2026-12-15T10:56:02.114",
  "source": "all designs from all methods in this session",
  "objectives": [
    {"metric": "manipulability", "direction": "max"},
    {"metric": "cost", "direction": "min"},
    {"metric": "weight", "direction": "min"}
  ],
  "max_values": [0.0213, 1874.6, 3.92]
}
```

**Reusing a scale.** Pass `--normalization <normalization.json or its session folder>`
to make a new run's hypervolumes directly comparable with an earlier one:
- The objective list (metrics, directions and order) must match exactly, or the run
  stops with an error before creating a session.
- The reused scale is passed to every method and used for the final recomputation.
- A new feasible design beyond the old scale triggers a warning, and its hypervolume
  is capped at the edge of the scale.

## Evaluation / metrics

Metrics are computed through a **pluggable registry**, so new metrics can be added
without touching the optimizers:

- `evaluation/base.py`: the `@register_metric(name)` decorator. `compute_all_metrics()`
  runs every registered function and merges the results into `design.metrics`.
- `evaluation/conditioning.py`: registers a `"conditioning"` metric that calls the
  external `micard-metrics` service (trac_ik-backed) over a Unix socket. The service
  samples configurations and computes manipulability `w` (the Yoshikawa index),
  `k_inv`, `k_min` and the collision fraction. It also computes torque-limited
  **static and dynamic measures**: payload capacity, whether the configured payload is
  held, joint torque utilization, gravity effort, dynamic manipulability `w_dyn`, and
  guaranteed acceleration. The static/dynamic measures need the `<inertial>` data that
  `urdf_export` writes, and they are only as good as the catalog's `nominal_torque_nm`
  (the URDF joint effort limit). `CONDITIONING_CONFIG` sets:
  - `objective_metric`: which per-configuration value becomes `manipulability`: `w`,
    `k_inv`, `k_min`, or the inertia-aware `w_dyn` / `acceleration_radius`.

  The payload, gravity, task direction and obstacles come from the problem config's
  scenario (see below), re-expressed in the frame of the mount port each design chose.

  If the service is unreachable, the metric returns `{}`, and a placeholder
  manipulability metric is used instead. The run then reports this in `warnings`.
- `evaluation/reachability_screen.py`: a **second, higher-fidelity stage** run only on
  the final exported Pareto designs, not the whole sweep. One batched
  `/optimize_at_poses` call checks reachability and the best-conditioned configuration
  against the problem config's pick-and-place `targets`, from the mount port the design
  chose. It reports conditioning quality only; reach and payload feasibility are
  enforced during the sweep by `targets.py`.
- `evaluation/targets.py`: registers a `"targets"` metric that runs **for every
  design**. It makes one `/optimize_at_poses` call over the same pick-and-place
  targets, using the service's `effort` objective with `payload_kg`: the least-torque
  reachable configuration at each target. It emits:
  - `target_reach_fraction`
  - `target_worst_utilization`: max joint torque / rated torque with the payload,
    over the reachable targets
  - `target_payload_capacity_min`: the weakest target (an unreachable one counts as
    0 kg)
  - per-target `target_reachable` / `target_payload_capacity`, keyed by target name

  With no `targets` in the problem config it emits nothing, and the `targets` and
  `payload` constraints are off. It costs roughly 0.2–1.2 s per design, so it dominates
  evaluation time on large GA budgets. If it fails for one design while the service is
  up, that design gets worst-case values, never a pass.
- `evaluation/structural.py`: a static worst-case check that produces the `yield` and
  `deflection` metrics:
  - **Pose:** the arm is held fully outstretched at right angles to gravity, the pose
    with the largest gravity load on every link.
  - **Loads:** the problem's gravity (standard gravity if it gives none) and its
    heaviest payload at the tip.
  - **Model:** each link is a cantilever clamped at its own joint. It bends under its
    own tube weight plus the weight of the motors, tubes and payload further out, each
    at its real distance from that joint.
  - **Not modelled:** acceleration loads, twisting, and flex in the joints and
    brackets. In zero g the static load is zero, so every tube passes this check.
- `evaluation/problem.py` (`RobotArmProblem` + `ProblemConfig`): the shared evaluation
  entry point all three optimizers call. **Objectives and constraints are
  config-driven**: they come from a `ProblemConfig` passed in at construction, with
  class-level defaults that reproduce the original mission setup. The caller (or the
  larger driving tool) supplies the config as a dict, a JSON string, or a JSON file
  path via `ProblemConfig.from_json(...)`.
  - **Objectives**: a list of `{"metric", "direction"}` entries. The default is
    `manipulability` (max), `cost` (min), `weight` (min), read from `design.metrics`
    after `compute_all_metrics()` runs. The service's real `manipulability` therefore
    replaces the placeholder automatically. `objective_keys`, `objective_min_max` and
    `num_objectives` are set per instance from the config.
  - **Constraints**: a list of declarative **bound** specs. Each produces a graded
    violation (`0.0` = satisfied, positive = distance to feasible), so the GA and PPO
    get a feasibility gradient instead of a flat penalty. Every constraint is a uniform
    `upper_bound` (violated when `metric > limit`) or `lower_bound` (violated when
    `metric < limit`) on a produced metric. The default set is:
    - `mass`: `upper_bound` on `weight` vs. the 50 kg launch-mass budget. Its `default`
      (used if `weight` were ever missing) is a large finite value, `1e6`, so a missing
      weight counts as fully violated while the config stays valid JSON.
    - `yield`: `lower_bound` on `min_yield_margin` at 0 (a margin below 0 means stress
      exceeded the allowable).
    - `deflection`: `upper_bound` on `max_deflection_ratio` at the 1% limit.
    - `dof`: `lower_bound` on `dof` at 1, as a flat `1.0` flag (zero-joint designs have
      no meaningful gradient). With `min_joints >= 1` it can never be violated; it is
      kept as a safety net for custom configs.
    - `targets`: `lower_bound` on `target_reach_fraction` at 1.0: every pick-and-place
      target must be reachable. The violation is the fraction missed.
    - `payload`: `upper_bound` on `target_worst_utilization` at 1.0. At every reachable
      target, the most-loaded joint must need at most its rated torque to hold the arm
      plus `payload_kg` (with no `payload_kg`, just the arm). Utilization is used
      instead of payload capacity because capacity floors at 0 kg for every arm that
      can't hold itself, which would leave the optimizer no gradient. The scale is wide
      (50, so 51× rated torque is a full violation) because arms from this catalog can
      need 40× or more. A constraint's `limit` or `scale` may also name `"payload_kg"`
      instead of a number.
    - *(removed)* `reach`: the placeholder `abs_reach_m ≥ 2 m` check is superseded by
      `targets`. `abs_reach_m` is still emitted, so a config can add it back.

    `targets` and `payload` carry `"skip_if_missing": true`: without the micard-metrics
    service they are not enforced, instead of failing the run. A warning is printed,
    and the skipped constraints are listed in the result's `warnings`, so a caller (or
    agent) can't mistake an unchecked run for a feasible one. **Check `warnings` before
    trusting feasibility.**

    > **Note:** the original single `structural` constraint has been split into two
    > uniform bound constraints, `yield` and `deflection`, so every constraint follows
    > the same declarative scheme. The only numeric difference from the old behavior is
    > that a design violating *both* now contributes two independent entries (each
    > clipped to `[0, 1]`) instead of one combined clipped entry. Which designs count
    > as feasible is unchanged.
  - `evaluate(genes)` decodes the genes into a `Design`, runs `compute_all_metrics()`,
    and returns `(objectives, is_constrained, constraint_vals, metrics)`.
    `is_constrained` is `True` when the total violation exceeds `feasibility_tol`, and
    `metrics["total_violation"]` holds that total. The decoded design is cached on
    `self.last_design`, so optimizers can save it via `session.save_design()`.
  - **Validation.** Objective directions, constraint types and names, and the scenario
    fields are checked at construction (fast fail). Metric *names* are validated on the
    first `evaluate()` call, against the keys the metrics actually produce rather than
    the registry names from `available_metrics()`. So an objective or constraint can
    reference any produced key (e.g. `abs_reach_m`, `min_yield_margin`) or the `dof`
    design attribute, and a mistyped key raises a clear "no metric produces" error on
    the first evaluation.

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
     "limit": 50.0, "scale": 50.0, "default": 1e6, "clip": [0.0, 1.0]},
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

(The scenario values above only illustrate the format; nothing in the code supplies
them. The caller defines the scenario.)

**Scenario fields.** All poses are in one shared world frame, Z up. micard-design-team
builds them from a project's `environment.json`; see `evaluation/scenario.py`. There
are no built-in values: without `targets` the `targets` and `payload` constraints are
off, and without `mount_ports` the base sits at the world origin. `rpy` is fixed-axis
roll-pitch-yaw in radians (URDF's convention, equal to micard-env's Z·Y·X
`rotation_deg`).
- `mount_ports`: `{name, position, rpy, touches?}` poses the arm's base can mount at.
  The base's +Z is the pose's +Z (the mount's outward surface normal). `touches` names
  the obstacles the base sits on, so the first link resting against that surface isn't
  counted as a collision. The design's `base_port` gene picks one, so their count
  replaces `--n-ports`.
- `targets`: `{name, position, rpy?, payload_kg?}`. Each is **the `tool0` pose that
  reaches the target**: +Z is the tool axis, pointing out of the tool and into the
  work, so `rpy: [π, 0, 0]` approaches straight down. This is micard-env's convention
  too: a work target's `rotation_deg` puts its +Z into the surface it sits on, and
  `micard_metrics` uses it as the `tool0` pose unchanged. `payload_kg` is what the arm
  holds at that target. A target with the same name as the chosen mount port is
  skipped (the arm can't reach the port it's bolted to).
- `obstacles`: `{name, position, rpy?}` plus exactly one of `box: [L, W, H]` (full
  extents), `cylinder: [radius, length]` (along Z), `sphere: radius`, or
  `mesh: <path the metrics service can open>` (with optional `up_axis: "y"` and
  `mesh_scale`, applied before the pose). Obstacles are registered with micard-metrics
  (collision checking on), in each design's mount frame.
- `payload_kg`: default mass for targets without their own `payload_kg`;
  `--payload-kg` overrides it. The configuration-sampling conditioning stage uses the
  heaviest payload in the scenario.
- `gravity`: `[x, y, z]` in m/s². `null` uses the service default, Earth gravity along
  −Z. Use `[0, 0, 0]` for orbit.
- `task_dir`: the direction the task works along (e.g. the insertion axis). Alpha/beta
  and the acceleration measures are taken along it. `null` leaves those out.

**Objective fields:** `metric` (any produced metric key) and `direction` (`"min"` or
`"max"`).

**Constraint fields:**
- `name`: unique label, used for logging and plot columns.
- `type`: `"upper_bound"` (violated when `metric > limit`) or `"lower_bound"` (violated
  when `metric < limit`).
- `metric`: the produced metric key (or the `dof` design attribute) to read.
- `limit`: the threshold the metric is compared against.
- `scale`: divides the raw overrun or shortfall to normalize it (usually the budget or
  requirement); clamped to at least `feasibility_tol`.
- `default`: fallback value when the metric key is missing. Use a finite number, so
  the config stays valid JSON.
- `clip`: `[low, high]` bounds on the final graded violation (default `[0.0, 1.0]`).
- `graded`: if `false`, any violation collapses to a flat `1.0` flag (used by `dof`).
- `skip_if_missing`: if `true`, the constraint is not enforced when no metric produces
  its key (reported in `warnings`).

**Usable metric keys** (anything the registered metrics emit):
- always: `manipulability`, `manipulability_max`, `cost`, `weight`, `motor_mass_kg`,
  `link_mass_kg`, `abs_reach_m`, `workspace_volume_m3`, `struct_feasible`,
  `struct_mass_kg`, `max_deflection_ratio`, `min_yield_margin`, `struct_payload_kg`,
  `struct_gravity_mps2`, `power_proxy`
- conditioning extras, when the service is up: `cond_w_mean`, `cond_k_inv_mean`,
  `cond_k_min_mean`, `cond_collision_fraction`
- static/dynamic extras, when the service is up: `payload_capacity_mean`/`_min`/`_max`,
  `holds_payload_fraction`, `worst_utilization_mean`/`_max`, `effort_mean`,
  `w_dyn_mean`, `acceleration_radius_mean`, `max_acceleration_mean`,
  `limiting_joint_most_common`, `cond_total_mass_kg`
- target extras, when the config has `targets` and the service is up:
  `target_reach_fraction`, `target_worst_utilization`, `target_payload_capacity_min`
- the special `dof` design attribute

## Outputs

- `outputs/urdf_export.py`: URDF and SRDF generation from a `Design`. Each link carries
  `<visual>`, `<collision>` (the same tube cylinder) and `<inertial>` (tube plus motor
  as a point mass at the joint). Frames follow ROS / ROS-Industrial (REP-103,
  ISO 9787), as in the UR and Franka descriptions:
  - `base_link` has +Z up (the mount's outward normal), with the arm rising out of it
    along +Z.
  - Each link grows along its own +X.
  - `flange` sits at the end of the last tube, with +X pointing out of it.
  - `tool0` is at the same point with +Z out (UR's `flange` → `tool0` rotation).
    `tool0` is the chain tip registered with micard-metrics.

  The SRDF disables collisions between adjacent links.
- `outputs/bom.py`: bill-of-materials export.
- `outputs/visualization.py`: the 3D viewer, the per-method Pareto plot, and the
  cross-method hypervolume comparison plot.
  - The **Pareto plot** (`outputs/<method>_design_space.html`) uses the problem's own
    objective directions. It distinguishes the feasible Pareto front (blue),
    feasible-but-dominated designs (light grey) and infeasible designs (light red),
    all at their raw objective values. It is 3D for 3+ objectives (showing the first
    three when there are more) and 2D for 2 objectives.
  - The **hypervolume plot** (`outputs/hypervolume_comparison.html`) shows a median
    line with an interquartile band across runs. When only one history is available,
    it plots that run. All methods are plotted on the session's shared scale.
- `utils/session.py`: a `Session` creates a timestamped folder
  `<output_root>/<session_id>/` (default `output_root="designs"`). The `session_id` is
  the start time, `YYYYmmdd_HHMMSS`. A run that starts in the same second under the
  same `output_root` gets `_2`, `_3`, … instead of sharing the folder. The folder has
  subfolders for every traceability artifact:
  - `designs/` (`save_design`, below)
  - `intermediate/` (`log_intermediate`): per-design objectives, GA/PPO training
    curves, reachability reports, and the run config, which also records the resolved
    problem config
  - `prompts/` and `responses/` (`log_prompt` / `log_response`), for any
    LLM-in-the-loop steps
  - `outputs/`: `design_points.csv` and the plots
  - `meta/`: the session id and creation time, logged automatically

  Every write is timestamped and JSON-serialized, so a full run can be reconstructed
  after the fact.
- The session root also holds `normalization.json`: the objective scale every method's
  final hypervolume was computed on (see
  [Objective normalization](#objective-normalization-normalizationjson)).
- **Strict JSON.** All JSON output (the `--json` result, `design.json`, intermediate
  logs) is strict JSON. Non-finite numbers are written as `null`, never `Infinity` or
  `NaN`, so browsers' `JSON.parse` can read it.
- Every feasible design the optimizers find is saved in its own folder,
  `designs/<design_id>/`:

  | File | Contents |
  |---|---|
  | `design.json` | the design (`Design.to_dict()`) with all its metrics; exported candidates also get their reachability report |
  | `robot.urdf`, `robot.srdf` | the arm, with `<robot name="<design_id>">`; self-contained, no meshes |
  | `bom.json`, `bom.csv` | bill of materials |
  | `viewer.html` | standalone 3D viewer |

  `design_id` matches the `design_id` column of `design_points.csv`. Each exported
  candidate in `run()`'s result carries its `design_id` and a `files` map of these
  paths, relative to `session_root`.

**`outputs/design_points.csv`** has one row per evaluated design, from every method.
The columns are `session_id`, `algorithm`, `design_id` (empty for infeasible designs,
which aren't saved), `feasible`, and then every metric key any design in the session
produced (blank where a design didn't produce it). The file is rewritten after each
method, so partial results survive a crash in a later method.

**`run()` result** (also what `--json` prints; values are illustrative):

```json
{
  "session_id": "20261215_105448",
  "session_root": ".../20261215_105448",
  "methods": {
    "random_search": {
      "name": "Random Search",
      "num_evaluated": 40,
      "num_feasible": 13,
      "final_hypervolume": 0.2229,
      "design_space_plot": ".../outputs/random_search_design_space.html",
      "designs": [
        {"name": "random_search_design_0", "rank": 0, "design_id": "design_105450_123456",
         "files": {"design": "designs/design_105450_123456/design.json",
                   "urdf": "designs/design_105450_123456/robot.urdf",
                   "srdf": "designs/design_105450_123456/robot.srdf",
                   "bom_json": "designs/design_105450_123456/bom.json",
                   "bom_csv": "designs/design_105450_123456/bom.csv",
                   "viewer": "designs/design_105450_123456/viewer.html"},
         "objectives": {"manipulability": 0.012, "cost": 900.0, "weight": 1.7},
         "hv_contribution": 0.041,
         "reachability": null}
      ]
    }
  },
  "hypervolume_plot": ".../outputs/hypervolume_comparison.html",
  "normalization": {"max_values": [0.0213, 1874.6, 3.92],
                    "source": "all designs from all methods in this session",
                    "file": ".../normalization.json"},
  "warnings": []
}
```

- `designs` are the top (up to 5) feasible Pareto designs, ordered by **exclusive
  hypervolume contribution** on the shared scale (the volume lost if that design were
  removed), largest first. `rank` 0 is the best. This favours a well-spread set of
  trade-offs over designs bunched in one corner.
- `warnings` is a list of strings for conditions that make the results less
  trustworthy:
  - constraints that were not enforced (`skip_if_missing` with no metric producing
    them)
  - micard-metrics conditioning unavailable (so manipulability is the placeholder
    estimate)
  - `n_ports > 1` with no `mount_ports` defined (every port is the world origin, so
    the `base_port` gene has no effect)

## Running

```bash
python main.py
python main.py --json                                  # one JSON line on stdout instead of a summary
python main.py --problem-config problem_config.json    # custom objectives/constraints
python main.py --normalization designs/20261215_105448 # reuse an earlier session's scale
```

Key parameters (see `run()` in `main.py`):

| Flag | Meaning |
|---|---|
| `--catalog-path` | Path to the component catalog JSON (default: the bundled `utils/dynamixel_single_axis.json`). |
| `--min-joints` | Min DoF an arm can have (default 4). Must be `<= --max-joints`. |
| `--max-joints` | Max DoF an arm can have (gene vector length; default 8). |
| `--n-ports` | Mount points for the base when the problem config defines no `mount_ports` (default 1, the world origin); ignored otherwise. Without `mount_ports`, every port is the origin, so values above 1 add a gene that does nothing (reported in `warnings`). |
| `--materials` | Comma-separated link materials the optimizer may choose for each link (default: all in `utils/materials.py`). |
| `--payload-kg` | Payload mass at the tip; overrides the problem config's `payload_kg`. |
| `--random-evals` | NFE for random search (defaults to `ga_pop * ga_gen` for a fair comparison). Must be at least 1. |
| `--ga-pop`, `--ga-gen` | GA population size / generations (default 10 / 8); also reused as PPO's `epochs` / `mini_batch_size`. |
| `--seed` | RNG seed for reproducibility (also seeds torch for PPO). |
| `--problem-config` | Path to a JSON file defining objectives and constraints (default: the built-in mission setup). |
| `--normalization` | A `normalization.json`, or the session folder holding one, from an earlier run. Reuses its objective scale so hypervolumes compare across sessions. The objectives must match. |
| `--no-random-search`, `--no-genetic-algorithm`, `--no-ppo` | Skip that method (default: all three run). |
| `--output-root` | Where the session folder is created (default: `designs`; see `Session`, above). |
| `--json` | Print `run()`'s result as one strict-JSON line on stdout instead of a human-readable summary. Progress output goes to stderr. |

**Input errors.** Inputs are validated before the session folder is created: the
design-space checks, the problem config, the reused normalization, the evaluation
budgets, and whether `torch` is installed when PPO is enabled. A bad input prints a
single `error: ...` line to stderr and exits with code 2, with no traceback and no
empty session folder.

**Running under micard-design-team.** The `design_optimization` tool runs this
checkout's own `.venv/bin/python main.py --json ...` as a subprocess. It writes
sessions under the project's `tool_artifacts/design_optimization/`, and appends each
session's `design_points.csv` to the project-wide `design_evaluation.csv`.

## Extending

- **New metric**: write `fn(design) -> dict`, decorate it with
  `@register_metric("name")` in a module under `evaluation/`, and
  `compute_all_metrics()` picks it up automatically. Its output keys immediately become
  usable as objective and constraint metrics in the problem config.
- **New objective or constraint**: no code change. Add an entry to the `objectives` or
  `constraints` list in a problem-config JSON. Objectives take a `metric` and a
  `direction`; constraints are `upper_bound` / `lower_bound` specs on any produced
  metric.
- **New optimizer**: implement `run_x(problem, session=None, max_values=None, **kwargs)`
  returning the shared result dict (including `max_values` and raw `all_obj`). If
  `max_values` is given, normalize with it; otherwise use
  `compute_max_values(all_obj)`. Raise a `ValueError` for impossible budgets (e.g. 0
  evaluations), so `main.py` reports a clean error. Then add it to the `method_objs`
  list in `run()`, with a matching enable/disable parameter and `--no-...` flag.
- **New catalog**: any JSON catalog works as long as its entries carry torque, weight
  and cost; `load_catalog()` filters out anything missing those.

## Dependencies

- `numpy`: required everywhere.
- `torch`: only needed if the PPO optimizer is used (imported lazily). Enabling PPO
  without it is a clean input error.
- `micard-metrics` service (Unix socket): optional. The optimizer looks for it at
  `run/api.sock` **relative to the working directory**, so run `main.py` from the
  directory that contains micard-metrics' `run/` folder (the design-team tool does
  this automatically). Conditioning, the target checks and reachability screening all
  fall back gracefully without it, and the result's `warnings` say so.
- `pytest`: development only, for the test suite.

## Tests

```bash
python -m pytest tests/
```

- `tests/test_pareto.py`:
  - hypervolume vs. a brute-force grid computation (2–4 objectives, with and without
    ties)
  - the Pareto mask
  - a monotone hypervolume history, and infeasible designs adding nothing
  - the default, explicit and reloaded scales giving identical histories
  - the hypervolume cap under a fixed scale
  - `DesignSpace` rejecting impossible joint ranges
  - infeasible designs in the GA being ranked by violation, not objectives
- A PPO actor test that checks the policy depends on the weight vector. It needs
  `torch` and is skipped without it.

## Known gaps / to revisit

- **Tube sizes are hard-coded** in `utils/materials.py`. They should move into an
  editable parts catalog like the motors, listing which sizes each material comes in,
  plus cost and stock lengths, so a subject-matter expert can change them without
  editing code.
- **A target without `rpy`** is approached straight down, which is not the same as
  "any orientation".
- **GA tournament** compares rank only; crowding distance is used only to fill the last
  front during environmental selection.
- **PPO critic**: `Critic` is unused. A critic that takes only the weight vector as
  input would be a valid upgrade over the batch-mean baseline.
- **Constraint clipping**: each constraint's violation is clipped at 1.0, and `dof` is
  a flat flag. If the GA stalls on a mostly infeasible population, widen the `scale`
  of whichever constraint is maxing out.