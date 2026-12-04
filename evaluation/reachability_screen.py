"""Pose-based reachability screening against the problem's targets.

High-fidelity stage of the two-step use case [9]: run only on feasible Pareto
designs, not the per-design sweep. Uses /optimize_at_poses, which returns
reachability + best-conditioned config per pose in one batched request and
flags unreachable poses rather than failing [micard-metrics]. The targets are
the problem config's pick-and-place poses (evaluation/scenario.py), in the
frame of the mount port the design chose.

Payload is not judged here: these configurations are chosen for conditioning,
not torque. evaluation/targets.py checks reach + payload for every design at
least-effort configurations, and feeds the 'targets'/'payload' constraints.
"""
from utils.metrics_client import MetricsClient
from evaluation.conditioning import CONDITIONING_CONFIG, register_design
from evaluation.scenario import mount_port, targets_in_base


SCREEN_CONFIG = {
    "objective_metric": "k_inv",   # best-conditioned way to reach each pose
    "seed": 0,
}


def screen_reachability(design, session=None, client=None):
    """Return per-target reachability + best value for a single Design.

    Runs one /optimize_at_poses call for all targets. Returns {} if the
    service is unreachable or the problem defines no targets, so this stage
    degrades gracefully like the rest.
    """
    targets = targets_in_base(design)
    client = client or MetricsClient(CONDITIONING_CONFIG["socket_path"])
    if design.dof == 0 or not targets or not client.available():
        return {}

    try:
        reg = register_design(client, design, session=session)
        chain_id = reg["chain_id"]

        resp = client.optimize_at_poses(
            chain_id,
            objective=SCREEN_CONFIG["objective_metric"],
            poses=[pose for _, pose, _ in targets],
            seed=SCREEN_CONFIG["seed"],
        )
        results = resp.get("results", resp)

        reachable = [bool(r.get("reachable")) for r in results]
        n_reach = int(sum(reachable))
        port = mount_port(design)

        report = {
            "reach_mount_port": None if port is None else port.get("name"),
            "reach_targets_total": len(targets),
            "reach_targets_reachable": n_reach,
            "reach_fraction": n_reach / len(targets),
            "reach_per_target": [
                {"target": name, "reachable": rc, "value": r.get("value")}
                for (name, _, _), rc, r in zip(targets, reachable, results)
            ],
        }

        if session:
            session.log_intermediate("reachability_screen", {
                "chain_id": chain_id, **report,
            })
        return report
    except Exception as exc:
        return {"reach_error": str(exc)}
