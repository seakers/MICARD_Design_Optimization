"""Tests for the configurable ProblemConfig / RobotArmProblem plumbing.

Run with:  pytest test_problem_config.py -v

These tests avoid the real catalog and micard-metrics service by stubbing the
design space and metric computation, so they exercise the config logic in
isolation: JSON round-trip, validation, default parity, and the Option A
constraint split (structural -> yield + deflection).
"""
import json

import numpy as np
import pytest

from evaluation.problem import (
    RobotArmProblem,
    ProblemConfig,
    _DEFAULT_OBJECTIVES,
    _DEFAULT_CONSTRAINTS,
)


# --- Test doubles ------------------------------------------------------------

class FakeDesign:
    """Minimal stand-in for a decoded Design."""
    def __init__(self, dof=3):
        self.dof = dof
        self.metrics = {}


class FakeDesignSpace:
    """Decodes genes into a FakeDesign with a controllable set of metrics.

    `metrics` is what compute_all_metrics will be monkeypatched to return, so
    tests can drive feasibility directly without the real evaluators.
    """
    def __init__(self, dof=3):
        self._dof = dof

    def build_gene_space(self):
        return [{"low": 0.0, "high": 1.0}]

    def decode(self, genes):
        return FakeDesign(dof=self._dof)


def make_problem(monkeypatch, metrics, config=None, dof=3):
    """Build a RobotArmProblem whose evaluate() sees `metrics`."""
    import evaluation.problem as problem_mod
    monkeypatch.setattr(problem_mod, "compute_all_metrics",
                        lambda design: dict(metrics))
    ds = FakeDesignSpace(dof=dof)
    return RobotArmProblem(ds, config=config)


# A realistic, fully-feasible metrics dict (matches the default objective/
# constraint keys). Weight < 50, reach >= 2, margins fine, deflection < 1%.
FEASIBLE_METRICS = {
    "manipulability": 0.42,
    "cost": 1200.0,
    "weight": 30.0,
    "min_yield_margin": 0.5,
    "max_deflection_ratio": 0.001,
    "abs_reach_m": 2.5,
}


# --- Config object -----------------------------------------------------------

def test_default_config_matches_module_defaults():
    cfg = ProblemConfig()
    assert cfg.objectives == _DEFAULT_OBJECTIVES
    assert cfg.constraints == _DEFAULT_CONSTRAINTS
    assert cfg.feasibility_tol == 1e-9


def test_json_round_trip_dict():
    cfg = ProblemConfig()
    restored = ProblemConfig.from_json(cfg.as_dict())
    assert restored.objectives == cfg.objectives
    assert restored.constraints == cfg.constraints
    assert restored.feasibility_tol == cfg.feasibility_tol


def test_json_round_trip_string():
    cfg = ProblemConfig()
    restored = ProblemConfig.from_json(json.dumps(cfg.as_dict()))
    assert restored.as_dict() == cfg.as_dict()


def test_from_json_file(tmp_path):
    cfg = ProblemConfig()
    path = tmp_path / "problem_config.json"
    path.write_text(json.dumps(cfg.as_dict()), encoding="utf-8")
    restored = ProblemConfig.from_json(str(path))
    assert restored.as_dict() == cfg.as_dict()


def test_from_json_passthrough_of_config_object():
    cfg = ProblemConfig()
    assert ProblemConfig.from_json(cfg) is cfg


def test_partial_json_fills_defaults():
    # Only objectives supplied -> constraints fall back to defaults.
    cfg = ProblemConfig.from_json({"objectives": [{"metric": "cost", "direction": "min"}]})
    assert cfg.constraints == _DEFAULT_CONSTRAINTS
    assert cfg.objectives == [{"metric": "cost", "direction": "min"}]


# --- Construction-time validation --------------------------------------------

def test_empty_objectives_rejected():
    with pytest.raises(RuntimeError, match="at least one objective"):
        RobotArmProblem(FakeDesignSpace(), config={"objectives": []})


def test_bad_direction_rejected():
    bad = {"objectives": [{"metric": "cost", "direction": "sideways"}]}
    with pytest.raises(RuntimeError, match="invalid direction"):
        RobotArmProblem(FakeDesignSpace(), config=bad)


def test_bad_constraint_type_rejected():
    bad = {
        "objectives": [{"metric": "cost", "direction": "min"}],
        "constraints": [{"name": "x", "type": "equals", "metric": "weight"}],
    }
    with pytest.raises(RuntimeError, match="invalid type"):
        RobotArmProblem(FakeDesignSpace(), config=bad)


def test_duplicate_constraint_name_rejected():
    bad = {
        "objectives": [{"metric": "cost", "direction": "min"}],
        "constraints": [
            {"name": "dup", "type": "upper_bound", "metric": "weight", "limit": 1},
            {"name": "dup", "type": "lower_bound", "metric": "weight", "limit": 1},
        ],
    }
    with pytest.raises(RuntimeError, match="Duplicate constraint name"):
        RobotArmProblem(FakeDesignSpace(), config=bad)


# --- Lazy metric-key validation (Option 1) -----------------------------------

def test_unknown_metric_key_caught_on_first_evaluate(monkeypatch):
    bad = {"objectives": [{"metric": "not_a_real_metric", "direction": "max"}]}
    # Construction succeeds (fast-fail only checks direction/type/dupes)...
    problem = make_problem(monkeypatch, FEASIBLE_METRICS, config=bad)
    # ...but the first evaluate() flags the unproduced key.
    with pytest.raises(RuntimeError, match="no metric produces"):
        problem.evaluate([0.5])


def test_dof_attribute_is_allowed_metric_key(monkeypatch):
    # 'dof' is read off the design, not from the metrics dict, and must validate.
    problem = make_problem(monkeypatch, FEASIBLE_METRICS)
    objectives, is_constrained, cons, metrics = problem.evaluate([0.5])
    assert problem._keys_validated is True


# --- Objective wiring --------------------------------------------------------

def test_instance_objectives_from_config(monkeypatch):
    cfg = {
        "objectives": [
            {"metric": "abs_reach_m", "direction": "max"},
            {"metric": "weight", "direction": "min"},
        ],
        "constraints": [],
    }
    problem = make_problem(monkeypatch, FEASIBLE_METRICS, config=cfg)
    assert problem.objective_keys == ("abs_reach_m", "weight")
    assert problem.objective_min_max == ["max", "min"]
    assert problem.num_objectives == 2
    objectives, *_ = problem.evaluate([0.5])
    assert objectives[0] == pytest.approx(2.5)   # abs_reach_m
    assert objectives[1] == pytest.approx(30.0)  # weight


# --- Default parity + Option A constraint split ------------------------------

def test_default_constraint_keys_split_structural():
    problem = RobotArmProblem(FakeDesignSpace())
    assert problem.constraint_keys == ("mass", "yield", "deflection", "dof",
                                       "targets", "payload")


def test_feasible_design_has_no_violation(monkeypatch):
    problem = make_problem(monkeypatch, FEASIBLE_METRICS)
    objectives, is_constrained, cons, metrics = problem.evaluate([0.5])
    assert is_constrained is False
    assert cons.sum() == pytest.approx(0.0)
    assert metrics["total_violation"] == pytest.approx(0.0)


def test_mass_violation_is_graded(monkeypatch):
    metrics = dict(FEASIBLE_METRICS, weight=75.0)  # 25 kg over the 50 kg budget
    problem = make_problem(monkeypatch, metrics)
    _, is_constrained, cons, _ = problem.evaluate([0.5])
    mass_idx = problem.constraint_keys.index("mass")
    assert is_constrained is True
    assert cons[mass_idx] == pytest.approx(25.0 / 50.0)  # 0.5


def test_yield_and_deflection_are_independent_entries(monkeypatch):
    # Violate BOTH structural sub-constraints at once.
    metrics = dict(FEASIBLE_METRICS, min_yield_margin=-0.3, max_deflection_ratio=0.02)
    problem = make_problem(monkeypatch, metrics)
    _, is_constrained, cons, _ = problem.evaluate([0.5])
    yi = problem.constraint_keys.index("yield")
    di = problem.constraint_keys.index("deflection")
    assert cons[yi] == pytest.approx(0.3)          # -(-0.3) / 1.0
    assert cons[di] == pytest.approx(0.01)         # (0.02 - 0.01) / 1.0
    # Option A: two independent entries, so the pair can exceed the old cap of 1.0.
    assert cons[yi] + cons[di] == pytest.approx(0.31)
    assert is_constrained is True


def test_dof_is_flat_flag(monkeypatch):
    # dof == 0 -> full flag of 1.0, no gradient.
    problem = make_problem(monkeypatch, FEASIBLE_METRICS, dof=0)
    _, is_constrained, cons, _ = problem.evaluate([0.5])
    di = problem.constraint_keys.index("dof")
    assert cons[di] == pytest.approx(1.0)
    assert is_constrained is True


def test_dropping_a_constraint(monkeypatch):
    # A caller can remove deflection entirely; it should no longer appear.
    cfg = ProblemConfig().as_dict()
    cfg["constraints"] = [c for c in cfg["constraints"] if c["name"] != "deflection"]
    metrics = dict(FEASIBLE_METRICS, max_deflection_ratio=0.9)  # would violate if present
    problem = make_problem(monkeypatch, metrics, config=cfg)
    _, is_constrained, cons, _ = problem.evaluate([0.5])
    assert "deflection" not in problem.constraint_keys
    assert is_constrained is False

# --- micard-metrics integration (no service needed) --------------------------

from utils.design import Design, Segment
from outputs.urdf_export import (design_to_urdf, design_to_srdf,
                                 segment_inertial, TIP_LINK)
from evaluation.structural import link_mass
from evaluation.conditioning import summarize_rows


def _arm():
    motor = {"nominal_torque_nm": 10.0, "weight_g": 300.0}
    return Design(segments=[Segment(motor, o, L, 0.04, 0.003)
                            for o, L in (("yaw", 0.3), ("pitch", 0.5), ("roll", 0.2))])


def test_urdf_links_carry_inertial_and_collision():
    design = _arm()
    robot = design_to_urdf(design)
    for i, seg in enumerate(design.segments):
        link = robot.find(f"link[@name='link_{i}']")
        assert link.find("collision/geometry/cylinder") is not None
        mass = float(link.find("inertial/mass").get("value"))
        assert mass == pytest.approx(link_mass(seg) + 0.3)
        com_x = float(link.find("inertial/origin").get("xyz").split()[0])
        assert 0.0 < com_x < seg.link_length_m / 2.0  # motor pulls COM toward joint


def test_segment_inertial_positive_without_motor_mass():
    seg = Segment({"nominal_torque_nm": 1.0}, "pitch", 0.4, 0.04, 0.003)
    mass, com_x, inertias = segment_inertial(seg)
    assert mass == pytest.approx(link_mass(seg))
    assert com_x == pytest.approx(0.2)
    assert all(i > 0 for i in inertias)


def test_urdf_flange_and_tool0_follow_ros_industrial():
    """flange: +X out of the last tube; tool0: same point, +Z out (approach axis)."""
    from evaluation.scenario import rpy_matrix
    design = _arm()
    robot = design_to_urdf(design)
    flange = robot.find("joint[@name='link_2-flange']")
    tool0 = robot.find("joint[@name='flange-tool0']")
    assert flange.get("type") == tool0.get("type") == "fixed"
    assert flange.find("parent").get("link") == "link_2"
    assert tool0.find("child").get("link") == TIP_LINK == "tool0"
    assert flange.find("origin").get("xyz").split()[0] == "0.2"   # end of the last tube
    R_flange = rpy_matrix([float(v) for v in flange.find("origin").get("rpy").split()])
    R_tool0 = R_flange @ rpy_matrix([float(v) for v in tool0.find("origin").get("rpy").split()])
    assert R_flange[:, 0] == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)   # flange +X out
    assert R_tool0[:, 2] == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)    # tool0 +Z out


def test_srdf_disables_adjacent_pairs():
    pairs = [(e.get("link1"), e.get("link2"))
             for e in design_to_srdf(_arm()).findall("disable_collisions")]
    assert pairs == [("link_0", "link_1"), ("link_1", "link_2")]


_ROW = {"w": 0.2, "k_inv": 0.1, "k_min": 0.3, "in_collision": False}


def test_summarize_rows_without_inertia_emits_no_statics():
    rows = [dict(_ROW, payload_capacity=None, w_dyn=None) for _ in range(3)]
    out = summarize_rows(rows, objective_key="w_dyn")
    assert "payload_capacity_mean" not in out
    assert "w_dyn_mean" not in out
    assert out["manipulability"] == pytest.approx(0.2)  # falls back to w


def test_summarize_rows_aggregates_statics():
    rows = [
        dict(_ROW, payload_capacity=1.0, holds_payload=True, limiting_joint="joint_1",
             worst_utilization=0.5, w_dyn=4.0, acceleration_radius=2.0),
        dict(_ROW, payload_capacity=3.0, holds_payload=False, limiting_joint="joint_1",
             worst_utilization=1.5, w_dyn=6.0, acceleration_radius=4.0, in_collision=True),
        dict(_ROW, payload_capacity=float("inf"), limiting_joint="joint_0"),
    ]
    out = summarize_rows(rows, objective_key="acceleration_radius", capacity_cap_kg=8.0)
    assert out["payload_capacity_mean"] == pytest.approx(4.0)  # inf counts as the cap
    assert out["payload_capacity_max"] == pytest.approx(8.0)
    assert out["payload_capacity_min"] == pytest.approx(1.0)
    assert out["holds_payload_fraction"] == pytest.approx(0.5)
    assert out["worst_utilization_max"] == pytest.approx(1.5)
    assert out["w_dyn_mean"] == pytest.approx(5.0)
    assert out["limiting_joint_most_common"] == "joint_1"
    assert out["cond_collision_fraction"] == pytest.approx(1.0 / 3.0)
    assert out["manipulability"] == pytest.approx(3.0)


# --- Scenario (mounts, targets, gravity) --------------------------------------

from evaluation import scenario as scn

DOWN = [np.pi, 0.0, 0.0]   # tool0 +Z (the tool axis) pointing straight down
SCENE = {
    "mount_ports": [{"name": "p0", "position": [0.0, 0.0, 0.0]},
                    {"name": "p1", "position": [0.5, 0.0, 0.0]},
                    # mounted on a +X-facing wall: base +Z along world +X
                    {"name": "wall", "position": [1.0, 0.0, 0.2], "rpy": [0.0, np.pi / 2, 0.0]}],
    "targets": [{"name": "p0", "position": [0.0, 0.0, 0.0], "rpy": DOWN},
                {"name": "p1", "position": [0.5, 0.0, 0.0], "rpy": DOWN},
                {"name": "pick", "position": [1.0, 0.3, 0.3], "rpy": DOWN,
                 "payload_kg": 0.5}],
    "obstacles": [{"name": "deck", "position": [0.0, 0.0, -0.05], "box": [2.0, 1.0, 0.1]}],
    "gravity": [0.0, 0.0, -9.81],
    "payload_kg": 0.25,
    "task_dir": [0.0, 0.0, -1.0],
}


class _Mounted:
    def __init__(self, base_port):
        self.base_port = base_port


def test_targets_expressed_in_mount_frame_and_mount_port_skipped():
    out = scn.targets_in_base(_Mounted(1), SCENE)
    assert [name for name, _, _ in out] == ["p0", "pick"]    # p1 is the mount
    T = np.array(out[1][1]["matrix"])
    assert T[:3, 3] == pytest.approx([0.5, 0.3, 0.3])       # pick, relative to p1
    # A target's rpy is the tool0 pose itself: +Z (the tool axis) points down.
    assert T[:3, 2] == pytest.approx([0.0, 0.0, -1.0])
    assert [m for _, _, m in out] == [0.25, 0.5]            # own payload, else default


def test_ui_work_target_on_a_surface_points_the_tool_into_it():
    # micard-ui's default for a work target placed on a box top: rotation_deg
    # [-180, 0, 180], whose +Z points into the surface. Taken as the tool0 pose
    # unchanged, the tool points down at the box -- not up out of it.
    scene = dict(SCENE, mount_ports=[], targets=[
        {"name": "on_top", "position": [0.5, 0.0, 0.5], "rpy": [-np.pi, 0.0, np.pi]}])
    (_, pose, _), = scn.targets_in_base(_Mounted(0), scene)
    assert np.array(pose["matrix"])[:3, 2] == pytest.approx([0.0, 0.0, -1.0])


def test_target_without_rpy_is_approached_straight_down():
    scene = dict(SCENE, mount_ports=[], targets=[{"name": "pick", "position": [0.5, 0.0, 0.2]}])
    (_, pose, _), = scn.targets_in_base(_Mounted(0), scene)
    T = np.array(pose["matrix"])
    assert T[:3, :3] == pytest.approx(scn.rpy_matrix([np.pi, 0.0, 0.0]))
    assert T[:3, 3] == pytest.approx([0.5, 0.0, 0.2])


def test_rotated_mount_rotates_targets_and_gravity():
    d = _Mounted(2)                                          # wall mount
    # Base +Z is world +X, so world -Z gravity lies along the base's +X.
    assert scn.gravity_in_base(d, SCENE) == pytest.approx([9.81, 0.0, 0.0])
    assert scn.task_dir_in_base(d, SCENE) == pytest.approx([1.0, 0.0, 0.0])
    pick = {n: pose for n, pose, _ in scn.targets_in_base(d, SCENE)}["pick"]
    # pick is 0.1 m above the mount (world +Z = base -X) and 0.3 m along +Y
    assert np.array(pick["matrix"])[:3, 3] == pytest.approx([-0.1, 0.3, 0.0])


def test_payload_spec_from_scenario():
    d = _Mounted(0)
    # Default: the heaviest payload anywhere in the scenario (pick's 0.5 kg).
    assert scn.payload_spec(d, scenario=SCENE) == {"mass": 0.5, "gravity": [0.0, 0.0, -9.81]}
    assert scn.payload_spec(d, mass_kg=0.25, scenario=SCENE)["mass"] == 0.25
    empty = dict(SCENE, payload_kg=None, gravity=None,
                 targets=[dict(t, payload_kg=None) for t in SCENE["targets"]])
    assert scn.payload_spec(d, scenario=empty) is None


def test_obstacles_in_mount_frame_and_mount_contact_ignored():
    scene = dict(SCENE, mount_ports=[dict(SCENE["mount_ports"][1], touches=["deck"])])
    d = _Mounted(0)
    d.dof = 3
    env = scn.environment_in_base(d, scene)
    assert env[0]["box"] == [2.0, 1.0, 0.1]
    assert env[0]["pose"]["xyz"] == pytest.approx([-0.5, 0.0, -0.05])
    assert env[0]["pose"]["quat"] == pytest.approx([0.0, 0.0, 0.0, 1.0])
    assert scn.disabled_collisions(d, scene) == [["link_0", "deck"]]


def test_matrix_quat_round_trip():
    for rpy in ([0.3, -1.2, 2.5], [np.pi, 0.0, 0.0], [0.0, np.pi / 2, 0.0]):
        R = scn.rpy_matrix(rpy)
        x, y, z, w = scn.matrix_quat(R)
        Rq = np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                       [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                       [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])
        assert Rq == pytest.approx(R, abs=1e-9)


def test_no_mount_ports_means_world_origin():
    scene = dict(SCENE, mount_ports=[])
    names = [n for n, _, _ in scn.targets_in_base(_Mounted(3), scene)]
    assert names == ["p0", "p1", "pick"]


def test_problem_config_scenario_round_trip():
    cfg = ProblemConfig.from_json({k: SCENE[k] for k in
                                   ("mount_ports", "targets", "gravity", "task_dir")})
    again = ProblemConfig.from_json(json.dumps(cfg.as_dict()))
    assert [t["name"] for t in again.targets] == ["p0", "p1", "pick"]
    assert again.gravity == [0.0, 0.0, -9.81]


@pytest.mark.parametrize("bad, match", [
    ({"targets": [{"position": [0, 0, 0]}]}, "name"),
    ({"targets": [{"name": "a", "position": [0, 0]}]}, "position"),
    ({"mount_ports": [{"name": "a", "position": [0, 0, 0]},
                      {"name": "a", "position": [1, 0, 0]}]}, "Duplicate"),
    ({"gravity": [0, -9.81]}, "gravity"),
    ({"obstacles": [{"name": "o", "position": [0, 0, 0]}]}, "exactly one"),
    ({"mount_ports": [{"name": "m", "position": [0, 0, 0], "touches": ["nope"]}]}, "unknown"),
    ({"targets": [{"name": "t", "position": [0, 0, 0], "payload_kg": -1}]}, "payload_kg"),
])
def test_bad_scenario_rejected(bad, match):
    with pytest.raises(RuntimeError, match=match):
        RobotArmProblem(FakeDesignSpace(), config=bad)


def test_problem_config_payload_kg_round_trip():
    assert ProblemConfig().payload_kg is None
    cfg = ProblemConfig.from_json({"payload_kg": 15})
    assert cfg.payload_kg == pytest.approx(15.0)
    assert ProblemConfig.from_json(cfg.as_dict()).payload_kg == pytest.approx(15.0)


def test_problem_config_rejects_negative_payload():
    with pytest.raises(RuntimeError, match="payload_kg"):
        RobotArmProblem(FakeDesignSpace(), config={"payload_kg": -1.0})


# --- Pick-and-place constraints ----------------------------------------------

from evaluation.targets import summarize_targets

TARGET_METRICS = {"target_reach_fraction": 1.0, "target_payload_capacity_min": 0.4,
                  "target_worst_utilization": 0.8}


def _cons(problem, genes=(0.5,)):
    _, is_constrained, cons, _ = problem.evaluate(list(genes))
    return dict(zip(problem.constraint_keys, cons)), is_constrained


def test_targets_constraint_graded_by_fraction_missed(monkeypatch):
    metrics = dict(FEASIBLE_METRICS, **dict(TARGET_METRICS, target_reach_fraction=0.75))
    cons, infeasible = _cons(make_problem(monkeypatch, metrics))
    assert cons["targets"] == pytest.approx(0.25)
    assert infeasible is True


def test_payload_constraint_graded_by_torque_utilization(monkeypatch):
    metrics = dict(FEASIBLE_METRICS, **dict(TARGET_METRICS, target_worst_utilization=0.9))
    cons, infeasible = _cons(make_problem(monkeypatch, metrics))
    assert cons["payload"] == 0.0 and infeasible is False

    metrics["target_worst_utilization"] = 1.4   # 40% over rated torque
    cons, infeasible = _cons(make_problem(monkeypatch, metrics))
    assert cons["payload"] == pytest.approx(0.4 / 50) and infeasible is True

    metrics["target_worst_utilization"] = 60.0  # clipped
    cons, _ = _cons(make_problem(monkeypatch, metrics))
    assert cons["payload"] == pytest.approx(1.0)


def test_config_ref_limit_resolves_payload_kg(monkeypatch):
    cfg = ProblemConfig().as_dict()
    cfg["payload_kg"] = 0.5
    cfg["constraints"].append({"name": "cap", "type": "lower_bound",
                               "metric": "target_payload_capacity_min",
                               "limit": "payload_kg", "scale": "payload_kg"})
    metrics = dict(FEASIBLE_METRICS, **TARGET_METRICS)   # 0.4 kg
    cons, _ = _cons(make_problem(monkeypatch, metrics, config=cfg))
    assert cons["cap"] == pytest.approx(0.1 / 0.5)
    cfg["payload_kg"] = None                             # no payload -> off
    cons, _ = _cons(make_problem(monkeypatch, metrics, config=cfg))
    assert cons["cap"] == 0.0


def test_service_constraints_skipped_when_service_down(monkeypatch, capsys):
    # FEASIBLE_METRICS has no target_* keys: what a run without the service sees.
    cons, infeasible = _cons(make_problem(monkeypatch, FEASIBLE_METRICS,
                                          config={"payload_kg": 0.25}))
    assert cons["targets"] == 0.0 and cons["payload"] == 0.0 and infeasible is False
    assert "not being enforced" in capsys.readouterr().out


def test_unknown_limit_reference_rejected():
    cfg = ProblemConfig().as_dict()
    cfg["constraints"][0]["limit"] = "payload_lbs"
    with pytest.raises(RuntimeError, match="payload_lbs"):
        RobotArmProblem(FakeDesignSpace(), config=cfg)


def test_summarize_targets_unreachable_counts_as_zero_capacity():
    rows = [{"reachable": True, "payload_capacity": 0.6, "worst_utilization": 0.7},
            {"reachable": True, "payload_capacity": float("inf"), "worst_utilization": 1.3},
            {"reachable": False, "payload_capacity": None}]
    out = summarize_targets(rows, ["a", "b", "pick"], capacity_cap_kg=1000.0)
    assert out["target_reach_fraction"] == pytest.approx(2 / 3)
    assert out["target_payload_capacity_min"] == 0.0
    assert out["target_payload_capacity"] == {"a": 0.6, "b": 1000.0, "pick": 0.0}
    assert out["target_reachable"] == {"a": True, "b": True, "pick": False}
    assert out["target_worst_utilization"] == pytest.approx(1.3)  # reachable only


class _PayloadRecordingClient:
    """Fake service: records the payload each optimize_at_poses call carried."""
    def __init__(self):
        self.calls = []

    def register_chain(self, *args, **kwargs):
        return {"chain_id": "c0", "has_inertia": True}

    def optimize_at_poses(self, chain_id, objective, poses, payload=None, **kwargs):
        self.calls.append((len(poses), payload["mass"] if payload else None))
        util = 0.5 if payload and payload["mass"] < 0.4 else 1.5
        return {"results": [{"reachable": True, "payload_capacity": 1.0,
                             "worst_utilization": util} for _ in poses]}


def test_targets_batched_by_payload(monkeypatch):
    import evaluation.targets as tg
    fake = _PayloadRecordingClient()
    monkeypatch.setattr(tg, "_client", lambda: fake)
    monkeypatch.setattr(tg, "register_design", lambda client, d, session=None:
                        client.register_chain())
    monkeypatch.setattr(tg, "targets_in_base", lambda d: scn.targets_in_base(d, SCENE))
    monkeypatch.setattr(tg, "payload_spec",
                        lambda d, mass_kg=None: scn.payload_spec(d, mass_kg, SCENE))
    d = _Mounted(1)
    d.dof = 3
    out = tg.target_metrics(d)
    assert sorted(fake.calls) == [(1, 0.25), (1, 0.5)]   # p0 at 0.25 kg, pick at 0.5 kg
    assert out["target_worst_utilization"] == pytest.approx(1.5)  # pick's heavier load


def test_first_link_grows_out_of_mount_surface():
    from evaluation.scenario import rpy_matrix
    joint = design_to_urdf(_arm()).find("joint[@name='joint_0']")
    rpy = [float(v) for v in joint.find("origin").get("rpy").split()]
    assert rpy_matrix(rpy)[:, 0] == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)  # link_0 +X = base +Z


# --- Design space: per-link material gene, tube table ---------------------------

from utils.design_space import DesignSpace
from utils.materials import MATERIALS, TUBE_PRESETS
from outputs.bom import build_bom

_MOTORS = [{"nominal_torque_nm": 1.0, "weight_g": 100.0, "cost_usd": 1.0}]


def _slot_genes(ds, slots, base_port=0):
    """Gene vector with the given (motor, orient, length, tube, material) slots."""
    genes = [base_port, len(slots)]
    for i in range(ds.max_joints):
        genes += list(slots[i]) if i < len(slots) else [0, 0, 0.1, 0, 0]
    return np.array(genes, dtype=float)


def test_material_is_a_per_link_gene():
    ds = DesignSpace(_MOTORS, max_joints=4, min_joints=2, n_ports=1)
    names = [g["name"] for g in ds.build_gene_space()]
    assert names[2:7] == ["motor_0", "orient_0", "link_0", "tube_0", "material_0"]
    assert len(names) == 2 + 4 * DesignSpace.SLOT_GENES
    cf = ds.materials.index("carbon_fiber")
    al = ds.materials.index("aluminum")
    d = ds.decode(_slot_genes(ds, [(0, 0, 0.3, 0, cf), (0, 1, 0.2, 9, al)]))
    assert [s.material for s in d.segments] == ["carbon_fiber", "aluminum"]
    assert (d.segments[0].tube_outer_d_m, d.segments[0].tube_wall_m) == TUBE_PRESETS[0]
    assert (d.segments[1].tube_outer_d_m, d.segments[1].tube_wall_m) == TUBE_PRESETS[9]
    # carbon fibre is lighter than aluminium for the same tube
    al_seg = Segment(**{**d.segments[0].__dict__, "material": "aluminum"})
    assert link_mass(d.segments[0]) < link_mass(al_seg)


def test_material_choices_can_be_restricted():
    ds = DesignSpace(_MOTORS, max_joints=4, n_ports=1, materials=["Carbon_Fiber"])
    assert ds.materials == ("carbon_fiber",)
    space = {g["name"]: g for g in ds.build_gene_space()}
    assert space["material_3"]["range"] == [0]
    rng = np.random.default_rng(0)
    for _ in range(20):
        d = ds.decode(ds.random_genes(rng))
        assert {s.material for s in d.segments} == {"carbon_fiber"}
    assert DesignSpace(_MOTORS, n_ports=1).materials == tuple(MATERIALS)
    with pytest.raises(KeyError):
        DesignSpace(_MOTORS, n_ports=1, materials=["unobtainium"])


def test_tube_table_has_thin_sizes_and_sane_walls():
    assert min(d for d, _ in TUBE_PRESETS) <= 0.020
    assert min(w for _, w in TUBE_PRESETS) <= 0.001
    assert all(0 < w < d / 2 for d, w in TUBE_PRESETS)
    assert TUBE_PRESETS == sorted(TUBE_PRESETS)


def test_bom_names_fractional_wall():
    seg = Segment(motor=_MOTORS[0], orientation="yaw", link_length_m=0.2,
                  tube_outer_d_m=0.025, tube_wall_m=0.0015, material="carbon_fiber")
    items, _ = build_bom(Design(segments=[seg]))
    link = [it for it in items if it["type"] == "structural_link"][0]
    assert link["part"] == "tube_25x1.5mm" and link["brand"] == "carbon_fiber"


# --- Structural load case: outstretched arm, scenario payload + gravity ------------

from evaluation.structural import structural, tube_area_moment
from utils.materials import get_material


def _seg(L, motor_g=0.0, d=0.04, wall=0.002, material="aluminum"):
    return Segment(motor={"weight_g": motor_g}, orientation="pitch", link_length_m=L,
                   tube_outer_d_m=d, tube_wall_m=wall, material=material)


def test_structural_single_link_matches_closed_form():
    seg = _seg(0.5)
    out = structural(Design(segments=[seg]), payload_kg=0.25, gravity_mps2=9.80665)
    E = get_material("aluminum").elastic_modulus_pa
    I = tube_area_moment(0.04, 0.002)
    F, w, L = 0.25 * 9.80665, link_mass(seg) * 9.80665 / 0.5, 0.5
    delta = F * L**3 / (3 * E * I) + w * L**4 / (8 * E * I)
    assert out["max_deflection_ratio"] == pytest.approx(delta / L)
    stress = (F * L + w * L**2 / 2) * 0.02 / I
    allow = get_material("aluminum").yield_strength_pa / 2.0
    assert out["min_yield_margin"] == pytest.approx((allow - stress) / allow)


def test_structural_root_moment_counts_distal_motors_at_their_distance():
    # Link 0 (0.4 m) carries motor 1 at 0.4 m, link 1's tube centred at
    # 0.4 + 0.15 m, and the payload at 0.7 m. Motor 0 is at its own clamp.
    segs = [_seg(0.4, motor_g=500), _seg(0.3, motor_g=300)]
    g = 9.80665
    m0, m1 = link_mass(segs[0]), link_mass(segs[1])
    root = g * (m0 * 0.2 + 0.3 * 0.4 + m1 * 0.55 + 0.25 * 0.7)
    I = tube_area_moment(0.04, 0.002)
    allow = get_material("aluminum").yield_strength_pa / 2.0
    out = structural(Design(segments=segs), payload_kg=0.25, gravity_mps2=g)
    # link 0's root is the most stressed (same tube, largest moment)
    assert out["min_yield_margin"] == pytest.approx((allow - root * 0.02 / I) / allow)
    # motors do load the arm: heavier distal motor -> less margin
    heavier = [_seg(0.4, motor_g=500), _seg(0.3, motor_g=900)]
    assert structural(Design(segments=heavier), payload_kg=0.25,
                      gravity_mps2=g)["min_yield_margin"] < out["min_yield_margin"]


def test_structural_uses_scenario_payload_and_gravity(monkeypatch):
    d = Design(segments=[_seg(0.5, motor_g=200), _seg(0.5, motor_g=200)])
    monkeypatch.setitem(scn.SCENARIO, "payload_kg", None)
    monkeypatch.setitem(scn.SCENARIO, "targets", [{"name": "a", "position": [0, 0, 0],
                                                    "payload_kg": 0.25}])
    monkeypatch.setitem(scn.SCENARIO, "gravity", [0.0, 0.0, -1.62])
    out = structural(d)
    assert out["struct_payload_kg"] == 0.25
    assert out["struct_gravity_mps2"] == pytest.approx(1.62)
    assert out["min_yield_margin"] == pytest.approx(
        structural(d, payload_kg=0.25, gravity_mps2=1.62)["min_yield_margin"])
    # no gravity vector -> standard gravity; no payloads -> 0 kg
    monkeypatch.setitem(scn.SCENARIO, "gravity", None)
    monkeypatch.setitem(scn.SCENARIO, "targets", [])
    out = structural(d)
    assert out["struct_payload_kg"] == 0.0
    assert out["struct_gravity_mps2"] == pytest.approx(9.80665)
    # zero g: no static load at all
    monkeypatch.setitem(scn.SCENARIO, "gravity", [0.0, 0.0, 0.0])
    out = structural(d)
    assert out["max_deflection_ratio"] == 0.0 and out["struct_feasible"]


# --- GA: constrained domination sees each member's own violation ---------------------

from optimization.genetic_algorithm import _fast_nondominated_sort, run_genetic_algorithm


def test_nondominated_sort_orders_infeasible_by_violation():
    objs = np.array([[1.0], [1.0], [1.0], [5.0]])
    viol = np.array([0.5, 0.1, 0.9, 0.0])         # #3 feasible, then 1, 0, 2
    fronts = _fast_nondominated_sort(objs, np.array([True]), viol)
    assert fronts == [[3], [1], [0], [2]]


class _ToyProblem:
    """One continuous gene x in [0, 10]; feasible only when x >= 9; minimise x."""
    design_space = [{"name": "x", "type": "continuous", "range": [0.0, 10.0]}]
    objective_min_max = ["min"]
    num_objectives = 1

    def evaluate(self, genes):
        x = float(genes[0])
        v = max(0.0, 9.0 - x) / 9.0
        return [x], v > 0, np.array([v]), {"x": x}


def test_ga_drives_violation_down_and_keeps_feasible():
    res = run_genetic_algorithm(_ToyProblem(), pop_size=12, n_gen=15,
                                rng=np.random.default_rng(0))
    feasible = ~np.asarray(res["all_constraints"], dtype=bool)
    last_gen = feasible[-12:]
    assert feasible.any() and last_gen.mean() > 0.5


# --- Session: one folder per saved design --------------------------------------------

from utils.session import Session


def test_save_design_writes_one_folder_per_design(tmp_path):
    session = Session(root=tmp_path, session_id="run1")
    seg = Segment(motor={"weight_g": 100.0, "cost_usd": 1.0, "nominal_torque_nm": 1.0},
                  orientation="pitch", link_length_m=0.3, tube_outer_d_m=0.025,
                  tube_wall_m=0.0015, material="carbon_fiber")
    design_id = session.save_design(Design(segments=[seg]), algorithm="genetic_algorithm",
                                    name="design_a")
    assert design_id == "design_a"
    folder = tmp_path / "run1" / "designs" / "design_a"
    assert sorted(p.name for p in folder.iterdir()) == sorted(Session.DESIGN_FILES.values())
    assert not list((tmp_path / "run1" / "designs").glob("*.*"))    # nothing flat
    files = session.design_files("design_a")
    assert files["urdf"] == "designs/design_a/robot.urdf"
    assert all((tmp_path / "run1" / p).exists() for p in files.values())
    assert '<robot name="design_a"' in (folder / "robot.urdf").read_text()
    data = json.loads((folder / "design.json").read_text())
    assert data["algorithm"] == "genetic_algorithm" and len(data["segments"]) == 1

    session.update_design_metrics("design_a", {"reach_fraction": 1.0})
    assert json.loads((folder / "design.json").read_text())["metrics"]["reach_fraction"] == 1.0


def test_sessions_started_in_the_same_second_get_their_own_folders(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import utils.session as session_mod

    class _FrozenNow:
        @staticmethod
        def now():
            from datetime import datetime as real
            return real(2026, 12, 8, 10, 10, 12)

    monkeypatch.setattr(session_mod, "datetime", _FrozenNow)
    with ThreadPoolExecutor(6) as pool:
        sessions = list(pool.map(lambda _: Session(root=tmp_path), range(6)))
    ids = sorted(s.session_id for s in sessions)
    assert ids == sorted(["20261208_101012"] + [f"20261208_101012_{n}" for n in range(2, 7)])
    assert len({s.root for s in sessions}) == 6
    # an explicit id is the caller's choice and may be reused
    assert Session(root=tmp_path, session_id="20261208_101012").session_id == "20261208_101012"
