"""Conditioning, static and dynamic metrics backed by the micard-metrics service.

Registers trac_ik-backed metrics into the evaluator registry so
compute_all_metrics picks them up transparently:

- kinematic conditioning (w, k_inv, k_min, collision fraction). 'w' is
  sqrt(det(J Jᵀ)) — the Yoshikawa index [micard-metrics README][MICARD 1.0.5]
  — and is exposed as 'manipulability' so it can drive the objective in place
  of the placeholder.
- static measures (payload_capacity, holds_payload, worst_utilization, effort)
  and dynamic measures (w_dyn, acceleration_radius, max_acceleration). These
  need the <inertial> data urdf_export now writes; they are torque-limited, so
  they are only as good as the catalog's nominal_torque_nm (the URDF effort).

Degrades gracefully: if the service is unreachable, returns {} and the
placeholder manipulability.py remains authoritative [MICARD 5.0].
"""
from collections import Counter
import math

import numpy as np
from xml.etree import ElementTree as ET

from evaluation.base import register_metric
from outputs.urdf_export import design_to_urdf, design_to_srdf, TIP_LINK
from utils.metrics_client import MetricsClient
from evaluation.scenario import (disabled_collisions, environment_in_base,
                                 payload_spec, task_dir_in_base)

# --- Easily-changed configuration (single place to edit when talking to team) ---
CONDITIONING_CONFIG = {
    "socket_path": "run/api.sock",
    # Which per-configuration value becomes 'manipulability' (maximized).
    # Kinematic: "w", "k_inv", "k_min". Inertia-aware: "w_dyn",
    # "acceleration_radius" (the service's 'a_min').
    "objective_metric": "w",
    "n_samples": 200,
    "collision": True,
    "enabled": True,
    "seed": 0,
    # Payload capacity is clipped to this before aggregating. A configuration
    # where no joint carries gravity torque (yaw axes vertical, roll joints
    # with the mass on their axis) is unbounded: the service returns inf or,
    # through round-off, ~1e16 kg, either of which would swamp a mean.
    "capacity_cap_kg": 1000.0,
}

_CLIENT = None
_SERVICE_OK = None


def _client():
    global _CLIENT, _SERVICE_OK
    if _CLIENT is None:
        _CLIENT = MetricsClient(CONDITIONING_CONFIG["socket_path"])
        _SERVICE_OK = CONDITIONING_CONFIG["enabled"] and _CLIENT.available()
    return _CLIENT if _SERVICE_OK else None


def _urdf_xml(design):
    root = design_to_urdf(design, name="micard_arm")
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")


def register_design(client, design, session=None, config=None):
    """Register a design's chain (URDF + SRDF + the scenario's obstacles, in the
    frame of the design's mount port); return the response.

    Registration is idempotent on the service side. Registration problems that
    would otherwise surface as "everything in collision" are logged.
    """
    config = config or CONDITIONING_CONFIG
    kwargs = {}
    environment = environment_in_base(design)
    if environment:
        kwargs["environment"] = environment
        disable = disabled_collisions(design)
        if disable:
            kwargs["disable_collisions"] = disable
    reg = client.register_chain(
        _urdf_xml(design), base_link="base_link", tip_link=TIP_LINK,
        srdf=ET.tostring(design_to_srdf(design), encoding="unicode"),
        collision=config["collision"], **kwargs,
    )
    if session and (reg.get("always_colliding_pairs")
                    or reg.get("missing_collision_geometry")):
        session.log_intermediate("chain_registration_warnings", {
            "chain_id": reg.get("chain_id"),
            "always_colliding_pairs": reg.get("always_colliding_pairs"),
            "missing_collision_geometry": reg.get("missing_collision_geometry"),
        })
    return reg


def _finite(values):
    out = []
    for v in values:
        if v is None:
            continue
        v = float(v)
        if math.isfinite(v):
            out.append(v)
    return out


def summarize_rows(rows, objective_key="w", capacity_cap_kg=None):
    """Aggregate per-configuration /metrics rows into flat design metrics."""
    if capacity_cap_kg is None:
        capacity_cap_kg = CONDITIONING_CONFIG["capacity_cap_kg"]
    def col(key):
        return _finite(r.get(key) for r in rows)

    def mean_max(key):
        vals = col(key)
        return (float(np.mean(vals)), float(np.max(vals))) if vals else (0.0, 0.0)

    w_mean, w_max = mean_max("w")
    kinv_mean, _ = mean_max("k_inv")
    kmin_mean, _ = mean_max("k_min")
    collide_frac = float(np.mean([1.0 if r.get("in_collision") else 0.0
                                  for r in rows])) if rows else 0.0

    out = {
        "cond_w_mean": w_mean,
        "cond_k_inv_mean": kinv_mean,
        "cond_k_min_mean": kmin_mean,
        "cond_collision_fraction": collide_frac,
    }

    # Static/dynamic measures: null for every row when the URDF has no
    # inertia, in which case nothing is emitted rather than a fabricated 0.
    # Unbounded (inf / round-off huge) counts as the cap, not as missing.
    capacity = [min(float(r["payload_capacity"]), capacity_cap_kg)
                for r in rows if r.get("payload_capacity") is not None
                and not math.isnan(float(r["payload_capacity"]))]
    if capacity:
        out["payload_capacity_mean"] = float(np.mean(capacity))
        out["payload_capacity_min"] = float(np.min(capacity))
        out["payload_capacity_max"] = float(np.max(capacity))
    holds = [r["holds_payload"] for r in rows if r.get("holds_payload") is not None]
    if holds:
        out["holds_payload_fraction"] = float(np.mean([1.0 if h else 0.0 for h in holds]))
    for key in ("worst_utilization", "effort", "w_dyn",
                "acceleration_radius", "max_acceleration"):
        vals = col(key)
        if vals:
            out[f"{key}_mean"] = float(np.mean(vals))
            if key == "worst_utilization":
                out["worst_utilization_max"] = float(np.max(vals))
    limiting = [r["limiting_joint"] for r in rows if r.get("limiting_joint")]
    if limiting:
        # Which actuator to upsize first: the joint most often torque-limiting.
        out["limiting_joint_most_common"] = Counter(limiting).most_common(1)[0][0]

    objective_mean = {
        "w": w_mean,
        "k_inv": kinv_mean,
        "k_min": kmin_mean,
        "w_dyn": out.get("w_dyn_mean"),
        "acceleration_radius": out.get("acceleration_radius_mean"),
    }.get(objective_key)
    if objective_mean is None:
        # Unknown key, or an inertia-aware objective with no inertia data.
        objective_mean = w_mean
    # Overwrite the placeholder: the chosen trac_ik measure becomes 'manipulability'.
    out["manipulability"] = objective_mean
    out["manipulability_max"] = w_max
    return out


@register_metric("conditioning")
def conditioning_metrics(design, session=None):
    """Batch-sample configurations and aggregate the service's metrics."""
    client = _client()
    if client is None or design.dof == 0:
        return {}  # graceful fallback: placeholder manipulability stays in charge

    try:
        reg = register_design(client, design, session=session)
        chain_id = reg["chain_id"]

        rng = np.random.default_rng(CONDITIONING_CONFIG["seed"])
        configs = rng.uniform(-np.pi, np.pi,
                              size=(CONDITIONING_CONFIG["n_samples"], design.dof)).tolist()
        rows = client.metrics(chain_id, configs,
                              task_dir=task_dir_in_base(design),
                              payload=payload_spec(design))
        rows = rows.get("results", rows)  # tolerate either envelope

        out = summarize_rows(rows, CONDITIONING_CONFIG["objective_metric"])
        out["cond_has_inertia"] = bool(reg.get("has_inertia"))
        out["cond_total_mass_kg"] = reg.get("total_mass")
        out["cond_source"] = "micard-metrics"
        return out
    except Exception as exc:
        # Any service hiccup -> fall back silently to the placeholder.
        return {"cond_error": str(exc)}
