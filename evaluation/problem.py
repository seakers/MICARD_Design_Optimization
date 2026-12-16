"""RobotArmProblem: evaluation entry point mirroring the Mission_Problem API.

Provides num_objectives, objective_min_max, evaluate(), and the
filter_des_space / choose_components hooks the optimizers expect [3].

Objectives and constraints are driven by a ProblemConfig (optionally loaded
from JSON). Defaults reproduce the original mission setup: objectives =
manipulability (max), cost (min), weight (min) [9]; constraints = mass, yield,
deflection, reach, dof. The original single 'structural' constraint is split
into two uniform bound constraints ('yield' + 'deflection'), so every
constraint is a declarative bound on a produced metric. All registered metrics
are still computed and stored [1].

Constraint values follow a GRADED convention: 0.0 when satisfied, positive and
proportional to the violation otherwise, giving optimizers a feasibility
gradient rather than a flat penalty [2].
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from evaluation.base import compute_all_metrics, available_metrics  # noqa: F401


# --- Default spec: reproduces the original hard-coded behavior exactly -------

_DEFAULT_OBJECTIVES = [
    {"metric": "manipulability", "direction": "max"},
    {"metric": "cost", "direction": "min"},
    {"metric": "weight", "direction": "min"},
]

# 'structural' is decomposed into 'yield' + 'deflection' (Option A). yield is a
# lower_bound on min_yield_margin at 0 (margin < 0 => stress over allowable);
# deflection is an upper_bound on max_deflection_ratio at the 1% limit used in
# structural.py [12]. mass carries the original 50 kg budget [2]. The old
# placeholder 'reach' (abs_reach_m >= 2 m) is superseded by 'targets' below;
# abs_reach_m is still emitted, so a config can add it back.
_DEFAULT_CONSTRAINTS = [
    {"name": "mass", "type": "upper_bound", "metric": "weight",
     "limit": 50.0, "scale": 50.0, "default": float(1e6), "clip": [0.0, 1.0]},
    {"name": "yield", "type": "lower_bound", "metric": "min_yield_margin",
     "limit": 0.0, "scale": 1.0, "default": 1.0, "clip": [0.0, 1.0]},
    {"name": "deflection", "type": "upper_bound", "metric": "max_deflection_ratio",
     "limit": 0.01, "scale": 1.0, "default": 0.0, "clip": [0.0, 1.0]},
    {"name": "dof", "type": "lower_bound", "metric": "dof",
     "limit": 1.0, "scale": 1.0, "default": 0.0, "graded": False},
    # Pick-and-place, from the micard-metrics service (evaluation/targets.py).
    # 'targets': every scenario target reachable; graded by the fraction missed.
    # 'payload': at every reachable target, the most-loaded joint needs at
    # most its rated torque to hold the arm plus payload_kg (utilization
    # <= 1.0). With payload_kg None it still requires holding the arm itself.
    # Graded over a wide range (51x rated torque = full 1.0 violation): arms
    # this catalog builds can need 40x+, and a narrow scale would flatten them
    # all to 1.0, leaving the optimizer no gradient.
    # skip_if_missing: without the service these are satisfied (with a warning)
    # rather than failing the run, matching the placeholder fallback elsewhere.
    {"name": "targets", "type": "lower_bound", "metric": "target_reach_fraction",
     "limit": 1.0, "scale": 1.0, "default": 0.0, "clip": [0.0, 1.0],
     "skip_if_missing": True},
    {"name": "payload", "type": "upper_bound", "metric": "target_worst_utilization",
     "limit": 1.0, "scale": 50.0, "default": 0.0, "clip": [0.0, 1.0],
     "skip_if_missing": True},
]

# Config values a constraint's "limit"/"scale" may name instead of a number.
_CONFIG_REFS = {"payload_kg"}

_VALID_TYPES = {"upper_bound", "lower_bound"}
_VALID_DIRECTIONS = {"min", "max"}

# Keys read directly off the Design object rather than the metrics dict.
# 'dof' is a design attribute, not a registered metric output key.
_DESIGN_ATTRS = {"dof"}


@dataclass
class ProblemConfig:
    """External spec for what to optimize and what counts as feasible.

    The larger tool can build this directly or load it from JSON via
    ProblemConfig.from_json(path_or_dict_or_jsonstring).
    """
    objectives: list = field(
        default_factory=lambda: [dict(o) for o in _DEFAULT_OBJECTIVES])
    constraints: list = field(
        default_factory=lambda: [dict(c) for c in _DEFAULT_CONSTRAINTS])
    feasibility_tol: float = 1e-9
    # Mass (kg) the arm must carry at its tip -- the requirement's payloadKg.
    # Fed to micard-metrics' static measures (holds_payload, payload margin)
    # and the reachability screen. None = no payload: capacity is still
    # reported, but nothing is checked against it.
    payload_kg: float = None
    # The task scenario, all in one shared world frame (see evaluation/scenario.py):
    # mount_ports  [{name, position, rpy, touches?}] where the base can mount;
    #              the base_port gene indexes this list.
    # targets      [{name, position, rpy?, payload_kg?}] tool0 poses: +Z is the
    #              tool axis, into the work (no rpy: straight down). A target
    #              named like the chosen mount port is skipped.
    # obstacles    [{name, position, rpy?, box|cylinder|sphere|mesh}] keep-out geometry.
    # gravity      [x, y, z] m/s^2; None = the service default (Earth, -Z).
    # task_dir     [x, y, z] direction the task works along, or None.
    mount_ports: list = field(default_factory=list)
    targets: list = field(default_factory=list)
    obstacles: list = field(default_factory=list)
    gravity: list = None
    task_dir: list = None

    @classmethod
    def from_json(cls, source):
        """Build from a ProblemConfig, a dict, a JSON file path, or a JSON string."""
        if isinstance(source, ProblemConfig):
            return source
        if isinstance(source, dict):
            data = source
        else:
            text = str(source)
            # Only try the filesystem for short, path-like strings. A JSON blob is
            # long and/or starts with '{'/'[', and would otherwise overflow the
            # OS filename limit inside Path.exists() (OSError: File name too long).
            looks_like_path = (
                len(text) < 260
                and "\n" not in text
                and not text.lstrip().startswith(("{", "["))
            )
            if looks_like_path:
                try:
                    p = Path(text)
                    if p.exists():
                        text = p.read_text(encoding="utf-8")
                except OSError:
                    pass  # not a usable path; fall through to JSON parsing
            data = json.loads(text)
        return cls(
            objectives=data.get("objectives", [dict(o) for o in _DEFAULT_OBJECTIVES]),
            constraints=data.get("constraints", [dict(c) for c in _DEFAULT_CONSTRAINTS]),
            feasibility_tol=float(data.get("feasibility_tol", 1e-9)),
            payload_kg=(None if data.get("payload_kg") is None
                        else float(data["payload_kg"])),
            mount_ports=[dict(p) for p in data.get("mount_ports") or []],
            targets=[dict(t) for t in data.get("targets") or []],
            obstacles=[dict(o) for o in data.get("obstacles") or []],
            gravity=data.get("gravity"),
            task_dir=data.get("task_dir"),
        )

    def as_dict(self):
        """JSON-serializable form, for logging into run_config [1]."""
        return {
            "objectives": self.objectives,
            "constraints": self.constraints,
            "feasibility_tol": self.feasibility_tol,
            "payload_kg": self.payload_kg,
            "mount_ports": self.mount_ports,
            "targets": self.targets,
            "obstacles": self.obstacles,
            "gravity": self.gravity,
            "task_dir": self.task_dir,
        }


class RobotArmProblem:
    # Kept as fallback class defaults so any legacy reference still resolves.
    OBJECTIVE_KEYS = ("manipulability", "cost", "weight")
    OBJECTIVE_MIN_MAX = ("max", "min", "min")
    # Default constraint vector order (for logging/plots). Now split so that
    # 'structural' -> 'yield' + 'deflection' under the uniform bound scheme.
    CONSTRAINT_KEYS = ("mass", "yield", "deflection", "dof", "targets", "payload")

    def __init__(self, design_space, config=None, feasibility_tol=None):
        self.design_space = design_space.build_gene_space()
        self._ds = design_space

        config = ProblemConfig.from_json(config) if config is not None else ProblemConfig()
        self.config = config
        self.feasibility_tol = (feasibility_tol if feasibility_tol is not None
                                else config.feasibility_tol)

        self._validate(config)

        # Instance-level objectives (prefer config over the class defaults).
        self.objective_keys = tuple(o["metric"] for o in config.objectives)
        self.objective_min_max = [o["direction"] for o in config.objectives]
        self.num_objectives = len(self.objective_keys)

        # Instance-level constraints.
        self._constraints = config.constraints
        self.constraint_keys = tuple(c["name"] for c in config.constraints)
        self.unenforced_constraints = []

        # Metric-key validation is deferred to the first evaluate() call, since
        # it must check against produced dict keys (e.g. abs_reach_m), not the
        # registry names available_metrics() returns (e.g. reachability) [3][4].
        self._keys_validated = False

    def _validate(self, config):
        """Fast-fail on structural config errors (directions/types/duplicates).

        Metric *name* validation happens lazily in evaluate() — see
        _validate_metric_keys — because available_metrics() lists registry
        names, not the dict keys metric functions emit [3][4][12].
        """
        if not config.objectives:
            raise RuntimeError("ProblemConfig must define at least one objective.")
        if config.payload_kg is not None and config.payload_kg < 0:
            raise RuntimeError(f"payload_kg must be >= 0, got {config.payload_kg!r}.")
        for key in ("gravity", "task_dir"):
            vec = getattr(config, key)
            if vec is not None and (len(vec) != 3 or not all(
                    isinstance(v, (int, float)) for v in vec)):
                raise RuntimeError(f"{key} must be [x, y, z], got {vec!r}.")
        for key in ("mount_ports", "targets", "obstacles"):
            names = set()
            for pose in getattr(config, key):
                name = pose.get("name")
                if not name:
                    raise RuntimeError(f"Every entry in {key} needs a 'name': {pose!r}.")
                if name in names:
                    raise RuntimeError(f"Duplicate name in {key}: {name!r}.")
                names.add(name)
                if len(pose.get("position") or []) != 3:
                    raise RuntimeError(f"{key} {name!r} needs 'position': [x, y, z].")
                if pose.get("rpy") is not None and len(pose["rpy"]) != 3:
                    raise RuntimeError(f"{key} {name!r} 'rpy' must be [r, p, y].")
        for t in config.targets:
            if t.get("payload_kg") is not None and t["payload_kg"] < 0:
                raise RuntimeError(f"target {t['name']!r} payload_kg must be >= 0.")
        obstacle_names = set()
        for o in config.obstacles:
            shapes = [s for s in ("box", "cylinder", "sphere", "mesh") if o.get(s) is not None]
            if len(shapes) != 1:
                raise RuntimeError(f"obstacle {o['name']!r} needs exactly one of "
                                   f"box / cylinder / sphere / mesh, got {shapes or 'none'}.")
            obstacle_names.add(o["name"])
        for p in config.mount_ports:
            unknown = set(p.get("touches") or []) - obstacle_names
            if unknown:
                raise RuntimeError(f"mount_port {p['name']!r} touches unknown "
                                   f"obstacles {sorted(unknown)}.")

        for o in config.objectives:
            if "metric" not in o:
                raise RuntimeError(f"Objective missing 'metric': {o!r}.")
            if o.get("direction") not in _VALID_DIRECTIONS:
                raise RuntimeError(
                    f"Objective {o.get('metric')!r} has invalid direction "
                    f"{o.get('direction')!r}; expected one of {_VALID_DIRECTIONS}.")

        seen = set()
        for c in config.constraints:
            if "metric" not in c:
                raise RuntimeError(f"Constraint missing 'metric': {c!r}.")
            for field_name in ("limit", "scale"):
                ref = c.get(field_name)
                if isinstance(ref, str) and ref not in _CONFIG_REFS:
                    raise RuntimeError(
                        f"Constraint {c.get('name')!r} {field_name} {ref!r} must be a "
                        f"number or one of {sorted(_CONFIG_REFS)}.")
            if c.get("type") not in _VALID_TYPES:
                raise RuntimeError(
                    f"Constraint {c.get('name')!r} has invalid type "
                    f"{c.get('type')!r}; expected one of {_VALID_TYPES}.")
            name = c.get("name")
            if name in seen:
                raise RuntimeError(f"Duplicate constraint name: {name!r}.")
            seen.add(name)

    def _validate_metric_keys(self, metrics):
        """One-time check that every referenced key is produceable.

        Valid keys = whatever the metrics dict contains this run, plus known
        Design attributes like 'dof'. Runs once on the first real design, which
        is a normal multi-joint design (so conditional keys are present) [4][12].
        """
        produceable = set(metrics) | _DESIGN_ATTRS
        optional = {c["metric"] for c in self._constraints if c.get("skip_if_missing")}
        referenced = ({o["metric"] for o in self.config.objectives}
                      | {c["metric"] for c in self._constraints})
        skipped = sorted((referenced & optional) - produceable)
        self.unenforced_constraints = skipped
        if skipped:
            print(f"WARNING: constraints on {skipped} are not being enforced: no "
                  f"metric produced them (is the micard-metrics service up?)")
        missing = referenced - produceable - optional
        if missing:
            raise RuntimeError(
                f"Config references metric keys that no metric produces: "
                f"{sorted(missing)}. Available keys this run: {sorted(produceable)}.")
        self._keys_validated = True

    def filter_des_space(self, var, current_design_context):
        return self.design_space

    def choose_components(self, var, current_design_context):
        return

    def _metric_value(self, spec, design, metrics):
        """Read a referenced value from either the Design object or metrics dict."""
        if spec["metric"] in _DESIGN_ATTRS:
            return float(getattr(design, spec["metric"]))
        return metrics.get(spec["metric"], spec.get("default", 0.0))

    def _resolve(self, value):
        """A number, or the config value a string like "payload_kg" names."""
        if isinstance(value, str):
            return getattr(self.config, value)
        return value

    def _eval_constraint(self, spec, design, metrics):
        """One graded violation value from a declarative bound spec [2].

        upper_bound: violated when value > limit  -> (value - limit) / scale
        lower_bound: violated when value < limit  -> (limit - value) / scale
        'graded': false collapses any shortfall to a flat 1.0 flag (e.g. dof).
        """
        if spec.get("skip_if_missing") and spec["metric"] not in metrics \
                and spec["metric"] not in _DESIGN_ATTRS:
            return 0.0
        limit = self._resolve(spec.get("limit", 0.0))
        scale = self._resolve(spec.get("scale", 1.0))
        if limit is None:
            return 0.0  # e.g. payload constraint with no payload_kg set
        scale = max(scale if scale is not None else 1.0, self.feasibility_tol)
        value = self._metric_value(spec, design, metrics)

        if spec["type"] == "upper_bound":
            raw = max(0.0, value - limit) / scale
        else:  # lower_bound
            raw = max(0.0, limit - value) / scale

        if spec.get("graded", True) is False:
            return 0.0 if raw <= 0.0 else 1.0

        lo, hi = spec.get("clip", [0.0, 1.0])
        return float(np.clip(raw, lo, hi))

    def _constraint_vals(self, design, metrics):
        """Graded violations: 0.0 = satisfied, positive = distance to feasible [2]."""
        return np.array(
            [self._eval_constraint(c, design, metrics) for c in self._constraints],
            dtype=float,
        )

    def evaluate(self, genes):
        """Return (objectives, is_constrained, constraint_vals, metrics).

        Matches the contract used across the optimizers [2][3].
        'is_constrained' is True when the design is INFEASIBLE.
        """
        design = self._ds.decode(np.asarray(genes, dtype=float))
        metrics = compute_all_metrics(design)

        if not self._keys_validated:
            self._validate_metric_keys(metrics)

        objectives = np.array([metrics.get(k, 0.0) for k in self.objective_keys],
                              dtype=float)

        constraint_vals = self._constraint_vals(design, metrics)
        total_violation = float(constraint_vals.sum())
        is_constrained = total_violation > self.feasibility_tol

        # Store the total violation so consumers (PPO reward, GA sort) can read it.
        metrics["total_violation"] = total_violation

        self.last_design = design
        return objectives, is_constrained, constraint_vals, metrics