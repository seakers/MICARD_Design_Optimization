"""Pick-and-place target reach + payload, per design, for the constraints.

Runs during the sweep (unlike reachability_screen, which only screens the
exported designs). One /optimize_at_poses call over the problem's targets
(evaluation/scenario.py), in the frame of the mount port the design chose,
with the service's 'effort' objective carrying that target's payload: at each
target it picks the reachable configuration needing the least joint torque,
which is the configuration that best answers "can the arm hold the payload
here". The service takes one payload per request, so targets are batched by
payload mass (one call per distinct mass).
Feeds two constraints in evaluation/problem.py:

- target_reach_fraction        -> 'targets' (every target reachable)
- target_worst_utilization     -> 'payload' (joint torque needed / rated, with
                                  the payload, at the worst reachable target;
                                  <= 1.0 means it holds the payload there)

target_worst_utilization rather than payload capacity drives the constraint
because capacity floors at 0 kg for every arm that cannot hold itself, which
gives the optimizer no gradient; utilization keeps falling as a design gets
lighter or stronger. target_payload_capacity_min is still reported.

Returns {} when the service is unreachable or the problem defines no targets;
those constraints are marked skip_if_missing. A failure for one design while
the service is up counts as worst case (nothing reached, no capacity) so an
error can never make a design look feasible.
"""
import math

from evaluation.base import register_metric
from evaluation.conditioning import CONDITIONING_CONFIG, _client, register_design
from evaluation.scenario import payload_spec, targets_in_base


@register_metric("targets")
def target_metrics(design, session=None):
    client = _client()
    targets = targets_in_base(design)
    if client is None or design.dof == 0 or not targets:
        return {}

    try:
        reg = register_design(client, design, session=session)
        if not reg.get("has_inertia"):
            return _worst_case("chain has no inertia; effort objective unavailable")
        rows = [None] * len(targets)
        by_mass = {}
        for i, (_, _, mass) in enumerate(targets):
            by_mass.setdefault(mass, []).append(i)
        for mass, idx in by_mass.items():
            resp = client.optimize_at_poses(
                reg["chain_id"], objective="effort",
                poses=[targets[i][1] for i in idx],
                seed=CONDITIONING_CONFIG["seed"],
                # mass None -> no payload; mass_kg=0.0 keeps payload_spec from
                # substituting the scenario's heaviest payload.
                payload=payload_spec(design, mass_kg=0.0 if mass is None else mass),
            )
            for i, row in zip(idx, resp.get("results", resp)):
                rows[i] = row
        return summarize_targets(rows, [name for name, _, _ in targets],
                                 CONDITIONING_CONFIG["capacity_cap_kg"])
    except Exception as exc:
        return _worst_case(str(exc))


# Stand-in utilization when no target is reachable (or on error): reach is
# constrained separately, this only has to be clearly infeasible.
_UNREACHED_UTILIZATION = 10.0


def _worst_case(error):
    return {"targets_error": error, "target_reach_fraction": 0.0,
            "target_payload_capacity_min": 0.0,
            "target_worst_utilization": _UNREACHED_UTILIZATION}


def summarize_targets(rows, names, capacity_cap_kg):
    """Flatten per-target rows into the constraint metrics.

    An unreachable target has no capacity: it counts as 0 kg, so the payload
    capacity is only nonzero when every target is reachable. Unbounded
    capacity (inf / round-off huge) counts as the cap.
    """
    n = len(rows)
    reachable = [bool(r.get("reachable")) for r in rows]
    caps = []
    for r, ok in zip(rows, reachable):
        cap = r.get("payload_capacity") if ok else None
        cap = 0.0 if cap is None or math.isnan(float(cap)) else float(cap)
        caps.append(min(cap, capacity_cap_kg))
    utils = [float(r["worst_utilization"]) for r, ok in zip(rows, reachable)
             if ok and r.get("worst_utilization") is not None]
    return {
        "target_worst_utilization": max(utils) if utils else _UNREACHED_UTILIZATION,
        "target_reach_fraction": sum(reachable) / n if n else 0.0,
        "target_payload_capacity_min": min(caps) if caps else 0.0,
        "target_reachable": dict(zip(names, reachable)),
        "target_payload_capacity": dict(zip(names, caps)),
    }
