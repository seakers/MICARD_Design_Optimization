"""PPO optimizer: generative transformer synthesis of fixed-length designs.

The actor emits a full gene vector in one pass, conditioned on a random
preference weight vector. Each epoch samples mini_batch_size designs, scores
them with a weighted-sum reward, and takes a PPO-clipped policy step with a
target-KL early stop. torch is imported locally so random search and the GA
still run without it. Returns the shared optimizer result contract.

Reward:
  - Feasible design:   weighted sum of normalized objectives, in [0, 1]
                       ("min" objectives flipped to 1 - norm).
  - Infeasible design: -1 - constraint_penalty * total_violation. Always below
                       every feasible design, and graded so that a design
                       closer to feasible scores higher (the same signal Deb's
                       rule gives the GA).

Normalization: the reward scale is the max_values handed in (main.py passes
random search's), or, if none is given, one derived from the first batch.
The untrained actor samples close to uniformly, so that first batch acts as
a small random-search pass.

Baseline: in this one-step problem the only state is the weight vector, so
the baseline is the batch-mean reward. A critic that scores the sampled
design is action-dependent and would bias the gradient, so none is used.
"""
import numpy as np

from utils.pareto import compute_max_values, pareto_progress


_DEFAULT_PARAMS = {
    "learning_rate": 3e-4,
    "clip_ratio": 0.2,
    "target_kl": 0.02,
    "update_iterations": 10,
    "constraint_penalty": 1.0,
}


def run_ppo_optimization(problem, epochs=40, mini_batch_size=32,
                         params=None, rng=None, session=None, max_values=None):
    import torch  # local import keeps torch optional
    from optimization.ppo_architecture import Actor

    if epochs < 1 or mini_batch_size < 1:
        raise ValueError(f"PPO needs epochs >= 1 and mini_batch_size >= 1, "
                         f"got epochs={epochs}, mini_batch_size={mini_batch_size}")

    rng = rng or np.random.default_rng()
    # Partial params override the defaults instead of replacing them all.
    params = {**_DEFAULT_PARAMS, **(params or {})}
    # torch draws its own samples; seed it from rng so --seed reproduces PPO too.
    torch.manual_seed(int(rng.integers(0, 2**31 - 1)))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"PPO using device: {device}")

    num_objectives = problem.num_objectives
    min_mask = np.array([mm.lower() == "min" for mm in problem.objective_min_max])

    actor = Actor(device, params, problem.design_space, num_objectives).to(device)
    # Dropout off: the log-prob recorded at sampling time and the one recomputed
    # in ppo_update must come from the same policy, or the ratio is noise before
    # any update has happened. eval() only disables dropout; gradients still flow.
    actor.eval()

    reward_scale = None if max_values is None else np.asarray(max_values, dtype=float)

    def scalar_reward(objectives, is_constrained, total_violation, weights):
        if is_constrained:
            return -1.0 - params["constraint_penalty"] * total_violation
        norm = np.asarray(objectives, dtype=float) / reward_scale
        signed = np.where(min_mask, 1.0 - norm, norm)
        # A fixed (handed-in) scale can be exceeded; keep the reward in [0, 1].
        return float(np.dot(weights, np.clip(signed, 0.0, 1.0)))

    all_des, all_obj = [], []
    all_constraints, all_constraint_vals = [], []
    all_metrics, all_design_ids = [], []
    all_actor_loss, all_kl, all_reward, all_feasible_frac, all_updates = [], [], [], [], []

    for epoch in range(epochs):
        # --- Sample a batch -------------------------------------------------
        batch = []  # (weights, genes, old_log_prob, objectives, is_constrained, total_violation)
        for _ in range(mini_batch_size):
            # Random preference weights, normalized to sum to 1.
            w = rng.random(num_objectives)
            w = w / w.sum()

            with torch.no_grad():
                genes, log_prob = actor.sample_action(w)
            objectives, is_constrained, cvals, metrics = problem.evaluate(genes)
            # The same sum the feasibility check uses (not the mean).
            total_violation = float(metrics.get("total_violation", np.sum(cvals)))
            batch.append((w, genes, float(log_prob),
                          np.asarray(objectives, dtype=float),
                          bool(is_constrained), total_violation))

            all_des.append(genes)
            all_obj.append(objectives)
            all_constraints.append(is_constrained)
            all_constraint_vals.append(cvals)
            all_metrics.append(metrics)
            if session and not is_constrained:
                design_id = session.save_design(problem.last_design, algorithm="ppo")
                all_design_ids.append(design_id)
            else:
                all_design_ids.append(None)

        if reward_scale is None:
            reward_scale = compute_max_values([b[3] for b in batch])
            print(f"PPO: no max_values given; reward scale from the first "
                  f"{mini_batch_size} designs: {reward_scale.tolist()}")
            if session:
                session.log_intermediate("ppo_reward_scale", {
                    "source": "first PPO batch",
                    "objectives": list(problem.objective_keys),
                    "max_values": reward_scale.tolist(),
                })

        # --- Advantages: reward minus batch-mean baseline -------------------
        rewards = np.array([scalar_reward(b[3], b[4], b[5], b[0]) for b in batch])
        advantages = rewards - rewards.mean()
        adv_std = advantages.std()

        # --- PPO-clipped actor update with target-KL early stop -------------
        actor_loss, kl, n_updates = 0.0, 0.0, 0
        if adv_std > 1e-8:  # identical rewards carry no signal; skip the step
            advantages = advantages / (adv_std + 1e-8)
            w_b = [b[0] for b in batch]
            g_b = [b[1] for b in batch]
            lp_b = [b[2] for b in batch]
            for _ in range(params["update_iterations"]):
                actor_loss, kl = actor.ppo_update(w_b, g_b, lp_b, advantages)
                n_updates += 1
                if kl > params["target_kl"]:
                    break

        avg_r = float(rewards.mean())
        feasible_frac = float(np.mean([not b[4] for b in batch]))
        all_actor_loss.append(actor_loss)
        all_kl.append(kl)
        all_reward.append(avg_r)
        all_feasible_frac.append(feasible_frac)
        all_updates.append(n_updates)

        if epoch % max(1, epochs // 10) == 0:
            print(f"PPO epoch {epoch}/{epochs} | reward {avg_r:.3f} | "
                  f"feasible {feasible_frac:.0%} | kl {kl:.4f} | "
                  f"actor {actor_loss:.4f} | updates {n_updates}")

        if session:
            session.log_intermediate(f"ppo_epoch_{epoch}", {
                "avg_reward": avg_r,
                "feasible_fraction": feasible_frac,
                "actor_loss": actor_loss,
                "kl": kl,
                "update_iterations_run": n_updates,
            })

    # --- Post-processing: Pareto front + hypervolume over all evaluations ---
    all_obj = np.array(all_obj, dtype=float)
    all_constraints = np.array(all_constraints, dtype=bool)

    # Same convention as the other optimizers: the scale handed in, else one
    # from every design this method evaluated. main.py recomputes every
    # method's history on one shared scale afterwards anyway.
    if max_values is None:
        max_values = compute_max_values(all_obj)
    max_values = np.asarray(max_values, dtype=float)
    pareto_front_obj, hypervolumes = pareto_progress(
        all_obj, all_constraints, problem.objective_min_max, max_values=max_values
    )

    n_valid = int(np.sum(~all_constraints))
    print(f"PPO: {n_valid} feasible designs of {len(all_obj)} evaluations.")

    if session:
        session.log_intermediate("ppo_training_curves", {
            "actor_loss": all_actor_loss,
            "kl": all_kl,
            "avg_reward": all_reward,
            "feasible_fraction": all_feasible_frac,
            "update_iterations_run": all_updates,
            "reward_scale": reward_scale.tolist(),
        })

    return {
        "all_des": all_des,
        "all_obj": all_obj,
        "all_constraints": all_constraints,
        "all_constraint_vals": all_constraint_vals,
        "all_metrics": all_metrics,
        "all_design_ids": all_design_ids,
        "pareto_front_obj": pareto_front_obj,
        "hypervolumes": hypervolumes,
        "num_objectives": num_objectives,
        "max_values": max_values,
        "reward_scale": reward_scale,
    }