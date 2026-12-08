"""URDF + SRDF export for a Design (XML output) [MICARD 4.0.1].

Mirrors the prototype's URDF conventions: chain grows along local +X, revolute
joint axes are X/Y/Z for roll/pitch/yaw, and links are cylinders [robot_chat 11].
The generated XML is directly consumable by the three.js viewer [robot_chat 11].
"""
from pathlib import Path
from xml.etree import ElementTree as ET

from utils.design import ORIENTATION_AXES
from utils.materials import get_material

# Frame conventions follow ROS / ROS-Industrial (REP-103, ISO 9787), the same
# as e.g. the UR and Franka descriptions:
# - base_link: +Z up = the mount's outward surface normal, and the arm rises
#   out of it along +Z. Each link grows along its own +X, so joint_0 is
#   rotated Ry(-pi/2) (link_0 +X = base +Z). A "roll" first joint is then a
#   turntable about the mount normal.
# - flange: at the far end of the last tube, +X pointing out of it.
# - tool0: same point, +Z pointing out (the approach axis); X/Y as UR's
#   flange->tool0. The chain tip registered with micard-metrics. Targets given
#   in another convention (micard-env approaches along a target's -Z) are
#   converted to tool0 poses in evaluation/scenario.py, not here.
# link_{n-1}'s own frame is at the last *joint*, so it is never the tip: it
# would drop the final tube from reach and put a payload on the joint axis.
FLANGE_LINK = "flange"
TIP_LINK = "tool0"
_BASE_RPY = "0 -1.5707963 0"
_FLANGE_TO_TOOL0_RPY = "1.5707963 0 1.5707963"   # tool0 +Z = flange +X

# KDL rejects a link with zero mass/inertia in some solvers; floor at negligible.
_MIN_MASS_KG = 1e-6
_MIN_INERTIA = 1e-9


def _axis_str(orientation):
    x, y, z = ORIENTATION_AXES[orientation]
    return f"{x} {y} {z}"


def segment_inertial(seg):
    """Mass, COM x-offset and principal inertias (Ixx, Iyy, Izz) of one link.

    The link is the tube (spanning 0..L along local +X) plus the motor that
    drives it, modelled as a point mass at the joint (x = 0). Assigning the
    motor to the child link rather than the parent does not change any gravity
    torque: it sits on this joint's axis, so only its position matters to the
    proximal joints. Inertias are about the combined COM, axes aligned with
    the link frame.
    """
    mat = get_material(seg.material)
    L = seg.link_length_m
    ro = seg.tube_outer_d_m / 2.0
    ri = max(ro - seg.tube_wall_m, 0.0)
    m_tube = 3.141592653589793 * (ro**2 - ri**2) * L * mat.density_kg_m3
    m_motor = (seg.motor.get("weight_g") or 0.0) / 1000.0
    mass = m_tube + m_motor
    if mass <= 0.0:
        return _MIN_MASS_KG, 0.0, (_MIN_INERTIA,) * 3

    com_x = m_tube * (L / 2.0) / mass
    # Thick-walled tube about its own centre, axis along X.
    i_axial = 0.5 * m_tube * (ro**2 + ri**2)
    i_trans = m_tube * (3.0 * (ro**2 + ri**2) + L**2) / 12.0
    # Parallel-axis shift of tube centre and motor point mass to the COM.
    i_trans += m_tube * (L / 2.0 - com_x) ** 2 + m_motor * com_x**2
    return (max(mass, _MIN_MASS_KG), com_x,
            (max(i_axial, _MIN_INERTIA), max(i_trans, _MIN_INERTIA),
             max(i_trans, _MIN_INERTIA)))


def _add_inertial(link, seg):
    mass, com_x, (ixx, iyy, izz) = segment_inertial(seg)
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", {"xyz": f"{com_x} 0 0", "rpy": "0 0 0"})
    ET.SubElement(inertial, "mass", {"value": f"{mass}"})
    ET.SubElement(inertial, "inertia", {
        "ixx": f"{ixx}", "ixy": "0", "ixz": "0",
        "iyy": f"{iyy}", "iyz": "0", "izz": f"{izz}"})


def _add_tube_geometry(link, tag, seg):
    """A <visual> or <collision> cylinder spanning the link along +X."""
    elem = ET.SubElement(link, tag)
    # Shift so the tube spans from the joint outward along +X.
    ET.SubElement(elem, "origin",
                  {"xyz": f"{seg.link_length_m / 2.0} 0 0",
                   "rpy": "0 1.5707963 0"})   # rotate +Z cylinder onto +X
    geometry = ET.SubElement(elem, "geometry")
    ET.SubElement(geometry, "cylinder",
                  {"radius": f"{seg.tube_outer_d_m / 2.0}",
                   "length": f"{seg.link_length_m}"})


def design_to_urdf(design, name="micard_arm"):
    """Build a URDF ElementTree for a Design [MICARD 4.0.1]."""
    robot = ET.Element("robot", {"name": name})

    # Base link (fixed mount on the platform port) [MICARD scenario].
    ET.SubElement(robot, "link", {"name": "base_link"})

    prev_link = "base_link"
    for i, seg in enumerate(design.segments):
        link_name = f"link_{i}"

        # Link: a cylinder along local +X (rotated from default +Z) [robot_chat 11].
        # <collision> mirrors <visual> so the metrics service's collision
        # checking sees the arm; <inertial> feeds its static/dynamic measures.
        link = ET.SubElement(robot, "link", {"name": link_name})
        _add_tube_geometry(link, "visual", seg)
        _add_tube_geometry(link, "collision", seg)
        _add_inertial(link, seg)

        # Revolute joint connecting prev_link -> this link.
        joint = ET.SubElement(robot, "joint",
                              {"name": f"joint_{i}", "type": "revolute"})
        ET.SubElement(joint, "parent", {"link": prev_link})
        ET.SubElement(joint, "child", {"link": link_name})
        # Place the child link one previous-link-length along +X (0 for first).
        offset = 0.0 if i == 0 else design.segments[i - 1].link_length_m
        ET.SubElement(joint, "origin", {"xyz": f"{offset} 0 0",
                                        "rpy": _BASE_RPY if i == 0 else "0 0 0"})
        ET.SubElement(joint, "axis", {"xyz": _axis_str(seg.orientation)})
        # Effort from the motor's nominal torque; limits generous for now [1].
        effort = seg.motor.get("nominal_torque_nm") or 0.0
        ET.SubElement(joint, "limit",
                      {"lower": "-3.14159", "upper": "3.14159",
                       "effort": f"{effort}", "velocity": "3.0"})

        prev_link = link_name

    # flange + tool0 at the far end of the last tube (see the conventions above).
    if design.segments:
        for parent, child, xyz, rpy in (
                (prev_link, FLANGE_LINK, f"{design.segments[-1].link_length_m} 0 0", "0 0 0"),
                (FLANGE_LINK, TIP_LINK, "0 0 0", _FLANGE_TO_TOOL0_RPY)):
            ET.SubElement(robot, "link", {"name": child})
            joint = ET.SubElement(robot, "joint",
                                  {"name": f"{parent}-{child}", "type": "fixed"})
            ET.SubElement(joint, "parent", {"link": parent})
            ET.SubElement(joint, "child", {"link": child})
            ET.SubElement(joint, "origin", {"xyz": xyz, "rpy": rpy})

    ET.indent(robot, space="  ")
    return robot


def design_to_srdf(design, name="micard_arm"):
    """Minimal SRDF declaring the arm as a planning group [MICARD 4.0.1]."""
    robot = ET.Element("robot", {"name": name})
    group = ET.SubElement(robot, "group", {"name": "arm"})
    for i in range(design.dof):
        ET.SubElement(group, "joint", {"name": f"joint_{i}"})
    # Adjacent tubes meet at their shared joint, so they always touch; without
    # these the metrics service would report every configuration in collision.
    for i in range(design.dof - 1):
        ET.SubElement(robot, "disable_collisions", {
            "link1": f"link_{i}", "link2": f"link_{i + 1}", "reason": "Adjacent"})
    ET.indent(robot, space="  ")
    return robot


def export_urdf(design, out_dir, name="micard_arm", basename=None):
    """Write <basename>.urdf and <basename>.srdf; return their paths [MICARD 4.0.1].

    `name` is the robot's name inside the files; `basename` (default: name)
    is the file stem.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = basename or name
    urdf_path = out_dir / f"{stem}.urdf"
    srdf_path = out_dir / f"{stem}.srdf"

    ET.ElementTree(design_to_urdf(design, name)).write(
        urdf_path, encoding="unicode", xml_declaration=True)
    ET.ElementTree(design_to_srdf(design, name)).write(
        srdf_path, encoding="unicode", xml_declaration=True)
    return urdf_path, srdf_path