"""Link structural model: circular-tube deflection + yield checks.

General beam physics with a small material table [Slack][utils.materials].
Placeholder for the required structural (FEM) engineering analysis
[MICARD 4.0.4].

Load case: the static worst case under the problem's gravity -- the arm held
fully outstretched at right angles to gravity, carrying the heaviest payload
in the problem (evaluation/scenario.py) at its tip. That pose maximises every
link's gravity bending moment whatever the joint angles, so a design that
passes here passes in every static pose. Each link is a cantilever clamped at
its proximal joint and loaded by
  - its own tube weight, spread along it;
  - everything further out (the motors at each later joint, the later tubes,
    the payload at the tip), each at its real distance from the clamp.
Motor i sits at joint i, at the clamp of link i, so it loads only links
0..i-1 (same convention as outputs/urdf_export.segment_inertial).

Not modelled: dynamic (acceleration) loads, torsion, joint/bracket
compliance. Under zero gravity the static load is zero and every tube passes;
acceleration loads would need their own load case.
"""
import numpy as np

from evaluation.base import register_metric
from evaluation import scenario
from utils.materials import get_material

STANDARD_GRAVITY = 9.80665   # m/s^2, when the problem gives no gravity vector


def tube_area_moment(outer_d, wall):
    """Second moment of area for a circular tube (m^4)."""
    ro = outer_d / 2.0
    ri = ro - wall
    return (np.pi / 4.0) * (ro**4 - ri**4)


def tube_area(outer_d, wall):
    ro = outer_d / 2.0
    ri = ro - wall
    return np.pi * (ro**2 - ri**2)


def link_mass(seg):
    mat = get_material(seg.material)
    area = tube_area(seg.tube_outer_d_m, seg.tube_wall_m)
    return area * seg.link_length_m * mat.density_kg_m3


@register_metric("structural")
def structural(design, payload_kg=None, gravity_mps2=None,
               max_deflection_ratio=0.01, safety_factor=2.0):
    """Evaluate each link as a cantilever in the outstretched pose; report worst margins.

    payload_kg defaults to the heaviest payload in the problem's scenario (0
    if it defines none); gravity_mps2 to the magnitude of the scenario's
    gravity (standard gravity if it gives none).

    - deflection: tip deflection of each link relative to its clamp, over its
      length; flagged if it exceeds max_deflection_ratio.
    - yield: bending stress M c / I at the clamp; flagged above yield / SF.
    Returns feasibility plus the total structural mass [MICARD 1.0.3].
    """
    if design.dof == 0:
        return {"struct_feasible": False, "struct_mass_kg": 0.0,
                "max_deflection_ratio": 0.0, "min_yield_margin": 0.0}

    if payload_kg is None:
        payload_kg = scenario.heaviest_payload_kg() or 0.0
    if gravity_mps2 is None:
        g_vec = scenario.SCENARIO["gravity"]
        gravity_mps2 = STANDARD_GRAVITY if g_vec is None else float(np.linalg.norm(g_vec))
    g = gravity_mps2

    total_mass = 0.0
    worst_defl_ratio = 0.0
    min_yield_margin = np.inf

    # Walk distal -> proximal. Beyond the current link's tip the arm carries
    # mass `beyond_kg` whose centre of mass is `beyond_arm_m` past that tip.
    beyond_kg = float(payload_kg)
    beyond_arm_m = 0.0
    for seg in reversed(design.segments):
        mat = get_material(seg.material)
        I = tube_area_moment(seg.tube_outer_d_m, seg.tube_wall_m)
        EI = mat.elastic_modulus_pa * I
        L = seg.link_length_m
        c = seg.tube_outer_d_m / 2.0
        m_link = link_mass(seg)
        total_mass += m_link

        # Loads at this link's tip from everything further out: a shear force
        # and a moment (that mass sits beyond the tip, not on it).
        F_tip = beyond_kg * g
        M_tip = beyond_kg * g * beyond_arm_m
        w = m_link * g / L if L > 0 else 0.0    # own weight per metre

        # Clamp (root) bending moment and tip deflection, superposed.
        moment = M_tip + F_tip * L + w * L**2 / 2.0
        if L > 0 and EI > 0:
            deflection = (F_tip * L**3 / (3.0 * EI) + M_tip * L**2 / (2.0 * EI)
                          + w * L**4 / (8.0 * EI))
            defl_ratio = deflection / L
        else:
            defl_ratio = 0.0
        worst_defl_ratio = max(worst_defl_ratio, defl_ratio)

        bending_stress = moment * c / I if I > 0 else np.inf
        allowable = mat.yield_strength_pa / safety_factor
        min_yield_margin = min(min_yield_margin, (allowable - bending_stress) / allowable)

        # Fold this link (tube centre at L/2 from its clamp) and its motor (at
        # the clamp) into what the next link inward carries beyond its tip.
        m_motor = (seg.motor.get("weight_g", 0.0) or 0.0) / 1000.0
        moment_about_clamp = beyond_kg * (L + beyond_arm_m) + m_link * L / 2.0
        beyond_kg += m_link + m_motor
        beyond_arm_m = moment_about_clamp / beyond_kg if beyond_kg > 0 else 0.0

    feasible = (worst_defl_ratio <= max_deflection_ratio and min_yield_margin >= 0.0)
    return {
        "struct_feasible": bool(feasible),
        "struct_mass_kg": float(total_mass),
        "max_deflection_ratio": float(worst_defl_ratio),
        "min_yield_margin": float(min_yield_margin),
        "struct_payload_kg": float(payload_kg),
        "struct_gravity_mps2": float(g),
    }
