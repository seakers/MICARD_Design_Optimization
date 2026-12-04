"""Material properties and preset tube cross-sections for link design."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    name: str
    density_kg_m3: float        # for weight
    elastic_modulus_pa: float   # for deflection
    yield_strength_pa: float    # for snapping


# Edit / extend this table freely. Values are typical engineering estimates.
MATERIALS = {
    "aluminum":     Material("aluminum",     2700.0,  69.0e9,  275.0e6),
    "steel":        Material("steel",        7850.0, 200.0e9,  250.0e6),
    "abs":          Material("abs",          1040.0,   2.3e9,   40.0e6),
    "carbon_fiber": Material("carbon_fiber", 1600.0,  70.0e9,  600.0e6),
}

# Preset tube cross-sections: (outer_diameter_m, wall_thickness_m), smallest
# first. The tube_i gene indexes this list, so reordering it changes what
# saved gene vectors decode to (saved Design JSON stores the sizes, not the
# index, and is unaffected). Every material can use every size; the
# structural checks reject cross-sections too weak for the load.
# TODO(revisit): move tube sizes (and per-material availability, cost, stock
# lengths) into an editable parts catalog like the motors, so an SME can
# change them without touching code [MICARD 2.0.3].
TUBE_PRESETS = [
    (0.020, 0.0010),
    (0.025, 0.0010),
    (0.025, 0.0015),
    (0.030, 0.0015),
    (0.040, 0.0015),
    (0.040, 0.0020),
    (0.050, 0.0020),
    (0.060, 0.0030),
    (0.080, 0.0030),
    (0.100, 0.0040),
]

DEFAULT_MATERIAL = "aluminum"


def get_material(name: str) -> Material:
    key = name.lower()
    if key not in MATERIALS:
        raise KeyError(f"Unknown material '{name}'. Options: {list(MATERIALS)}")
    return MATERIALS[key]