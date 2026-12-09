"""The task scenario the problem config defines: mounts, targets, obstacles,
gravity, payload.

Nothing here is hard-coded: main.py calls configure() with the ProblemConfig,
and the micard-metrics stages (conditioning, targets, reachability_screen)
read the active scenario from this module, the same way they read
CONDITIONING_CONFIG. micard-design-team builds the config from a project's
environment.json (micard-env/1), whose conventions this follows.

All poses are in one shared world frame (the environment's), Z up:

- mount_ports: where the arm's base can be mounted, as
  {name, position, rpy, touches?}. The base_link frame sits at the pose; the
  base's +Z is the pose's +Z (the mount's outward surface normal). `touches`
  lists obstacle names the base is mounted on: the first link sits flush
  against them, so that contact is not a collision. The design's base_port
  gene indexes this list.
- targets: target poses, as {name, position, rpy?, payload_kg?}. The pose
  is the tool0 pose that reaches the target: +Z is the tool axis, pointing
  out of the tool and into the work (the ROS-Industrial tool0 convention,
  and micard-env's: a work target's rotation_deg puts its +Z into the
  surface it is placed on, and micard_metrics takes it as the tool0 pose
  as is). So rpy (pi, 0, 0) approaches straight down. rpy may be omitted:
  the target is then approached straight down (TARGET_DEFAULT_RPY) --
  TODO(revisit): that is not the same as "any orientation".
  payload_kg is what the arm holds at that target (falls back to the
  config-wide payload_kg). A target named like the chosen mount port is
  skipped -- the arm cannot reach the port it is bolted to.
- obstacles: static keep-out geometry, as {name, position, rpy?, and one of
  box: [L, W, H] (full extents) | cylinder: [radius, length] (along Z) |
  sphere: radius | mesh: path the metrics service can open (with optional
  up_axis "y"|"z" and mesh_scale, applied before the pose)}.
- gravity: acceleration vector; None leaves it to the service, which assumes
  [0, 0, -9.80665] in the arm's base frame.
- payload_kg: default mass held at a target without its own payload_kg.
- task_dir: direction the task works along (alpha/beta and the acceleration
  measures are taken along it); None leaves those out.

Per design, everything is re-expressed in the arm's base frame (the chosen
mount port), which is what the metrics service works in.
"""
import numpy as np

SCENARIO = {
    "mount_ports": [],
    "targets": [],
    "obstacles": [],
    "gravity": None,
    "payload_kg": None,
    "task_dir": None,
}


def configure(config):
    """Install a ProblemConfig's scenario as the active one."""
    SCENARIO["mount_ports"] = [dict(p) for p in (config.mount_ports or [])]
    SCENARIO["targets"] = [dict(t) for t in (config.targets or [])]
    SCENARIO["obstacles"] = [dict(o) for o in (config.obstacles or [])]
    SCENARIO["gravity"] = None if config.gravity is None else list(config.gravity)
    SCENARIO["payload_kg"] = config.payload_kg
    SCENARIO["task_dir"] = None if config.task_dir is None else list(config.task_dir)


# --- Rotations ---------------------------------------------------------------

def rpy_matrix(rpy):
    """Fixed-axis roll-pitch-yaw (URDF convention): R = Rz(y) Ry(p) Rx(r)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ])


def matrix_quat(R):
    """Rotation matrix -> unit quaternion (x, y, z, w)."""
    m = np.asarray(R, dtype=float)
    tr = np.trace(m)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s,
             (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k])
        q = [0.0, 0.0, 0.0, (m[k, j] - m[j, k]) / s]
        q[i] = 0.25 * s
        q[j] = (m[j, i] + m[i, j]) / s
        q[k] = (m[k, i] + m[i, k]) / s
    q = np.asarray(q)
    return (q / np.linalg.norm(q)).tolist()


def pose_matrix(pose):
    """4x4 transform for a {position, rpy?} pose (rpy defaults to identity)."""
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(pose.get("rpy") or (0.0, 0.0, 0.0))
    T[:3, 3] = pose["position"]
    return T


# --- Per-design views ----------------------------------------------------------

def mount_port(design, scenario=None):
    """The mount port the design's base_port gene selects, or None (world origin)."""
    ports = (scenario or SCENARIO)["mount_ports"]
    if not ports:
        return None
    return ports[int(design.base_port) % len(ports)]


def _world_to_base(design, scenario):
    port = mount_port(design, scenario)
    return np.eye(4) if port is None else np.linalg.inv(pose_matrix(port))


def target_payload_kg(target, scenario=None):
    """Mass held at this target: its own payload_kg, else the config-wide one."""
    scenario = scenario or SCENARIO
    own = target.get("payload_kg")
    return own if own is not None else scenario["payload_kg"]


# A target without rpy: tool0 +Z pointing straight down (world -Z).
TARGET_DEFAULT_RPY = (np.pi, 0.0, 0.0)


def targets_in_base(design, scenario=None):
    """[(name, {"matrix": 4x4}, payload_kg), ...]: the tool0 pose for each
    target, in the arm's base frame.

    Skips the target named like the chosen mount port.
    """
    scenario = scenario or SCENARIO
    port = mount_port(design, scenario)
    skip = None if port is None else port.get("name")
    inv = _world_to_base(design, scenario)
    out = []
    for t in scenario["targets"]:
        if skip is not None and t.get("name") == skip:
            continue
        pose = t if t.get("rpy") is not None else dict(t, rpy=TARGET_DEFAULT_RPY)
        out.append((t.get("name"),
                    {"matrix": (inv @ pose_matrix(pose)).tolist()},
                    target_payload_kg(t, scenario)))
    return out


def _vector_in_base(design, scenario, key):
    scenario = scenario or SCENARIO
    if scenario[key] is None:
        return None
    inv = _world_to_base(design, scenario)
    return (inv[:3, :3] @ np.asarray(scenario[key], dtype=float)).tolist()


def gravity_in_base(design, scenario=None):
    """Gravity in the arm's base frame, or None to use the service default."""
    return _vector_in_base(design, scenario, "gravity")


def task_dir_in_base(design, scenario=None):
    """The task direction in the arm's base frame, or None."""
    return _vector_in_base(design, scenario, "task_dir")


def heaviest_payload_kg(scenario=None):
    """The largest payload the scenario has the arm carry, or None."""
    scenario = scenario or SCENARIO
    masses = [m for m in [scenario["payload_kg"]]
              + [t.get("payload_kg") for t in scenario["targets"]] if m is not None]
    return max(masses) if masses else None


def payload_spec(design, mass_kg=None, scenario=None):
    """The service's 'payload' body for this design, or None if nothing to send.

    mass_kg defaults to the heaviest payload in the scenario (what the
    configuration-sampling conditioning stage evaluates against).
    """
    scenario = scenario or SCENARIO
    if mass_kg is None:
        mass_kg = heaviest_payload_kg(scenario)
    payload = {}
    if mass_kg is not None:
        payload["mass"] = float(mass_kg)
    gravity = gravity_in_base(design, scenario)
    if gravity is not None:
        payload["gravity"] = gravity
    return payload or None


def environment_in_base(design, scenario=None):
    """The obstacles as the service's 'environment' objects, in the base frame."""
    scenario = scenario or SCENARIO
    inv = _world_to_base(design, scenario)
    out = []
    for o in scenario["obstacles"]:
        T = inv @ pose_matrix(o)
        obj = {"name": o["name"],
               "pose": {"xyz": T[:3, 3].tolist(), "quat": matrix_quat(T[:3, :3])}}
        for key in ("box", "cylinder", "sphere", "mesh", "up_axis", "mesh_scale"):
            if o.get(key) is not None:
                obj[key] = o[key]
        out.append(obj)
    return out


def disabled_collisions(design, scenario=None):
    """[[link, obstacle], ...] contacts that are by design, not collisions.

    The base sits on the obstacles its mount port `touches`, and link_0 starts
    at the base, flush against that surface.
    """
    port = mount_port(design, scenario)
    if port is None or design.dof == 0:
        return []
    return [["link_0", name] for name in port.get("touches") or []]
