"""Session management + traceability logging.

Creates a per-session datestring directory and provides structured logging of
designs, prompts, LLM responses, intermediate optimizer results, and model/
version metadata, per the traceability requirements [MICARD 5.0].
"""
import json
from datetime import datetime
from pathlib import Path

from outputs.urdf_export import export_urdf
from outputs.bom import export_bom
from outputs.visualization import export_viewer


class Session:
    def __init__(self, root="designs", session_id=None):
        # Without an explicit id, the session id is the start time to the
        # second, claimed with an exclusive mkdir: a second run starting in
        # the same second under the same root (two agents in one project)
        # gets <time>_2, _3, ... rather than silently sharing the folder. An
        # explicit session_id is the caller's choice and may reuse a folder.
        if session_id is None:
            self.session_id, self.root = self._claim(Path(root),
                                                     datetime.now().strftime("%Y%m%d_%H%M%S"))
        else:
            self.session_id, self.root = session_id, Path(root) / session_id
        # Subfolders reflect the required output/traceability artifacts [MICARD 4.0, 5.0].
        self.dirs = {
            "designs": self.root / "designs",
            "prompts": self.root / "prompts",          # LLM prompts [5.0.2]
            "responses": self.root / "responses",       # LLM responses [5.0.3]
            "intermediate": self.root / "intermediate", # optimizer intermediates [5.0.4]
            "outputs": self.root / "outputs",           # URDF/SRDF/BOM/etc. [4.0]
            "meta": self.root / "meta",                 # model/version info [5.0.5]
        }
        for d in self.dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        self._log_meta({"session_id": self.session_id,
                        "created": datetime.now().isoformat()})

    @staticmethod
    def _claim(root, base):
        root.mkdir(parents=True, exist_ok=True)
        n = 1
        while True:
            session_id = base if n == 1 else f"{base}_{n}"
            try:
                (root / session_id).mkdir()
                return session_id, root / session_id
            except FileExistsError:
                n += 1

    def _timestamp(self):
        return datetime.now().strftime("%H%M%S_%f")

    # One folder per saved design, designs/<design_id>/, holding these files
    # (paths relative to the session root; see design_files()).
    DESIGN_FILES = {
        "design": "design.json",      # Design.to_dict(): genes decoded + every metric
        "urdf": "robot.urdf",         # robot named <design_id>; self-contained, no meshes
        "srdf": "robot.srdf",
        "bom_json": "bom.json",
        "bom_csv": "bom.csv",
        "viewer": "viewer.html",      # standalone three.js viewer
    }

    def design_dir(self, design_id):
        return self.dirs["designs"] / design_id

    def design_files(self, design_id):
        """{kind: path relative to the session root} for a saved design."""
        return {kind: f"designs/{design_id}/{fname}"
                for kind, fname in self.DESIGN_FILES.items()}

    def save_design(self, design, algorithm, name=None):
        """Persist a Design (complete or partial) for future reference [5.0.1].

        Writes designs/<id>/ (see DESIGN_FILES) and returns the id.
        """
        name = name or f"design_{self._timestamp()}"
        folder = self.design_dir(name)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / self.DESIGN_FILES["design"]).write_text(
            json.dumps(design.to_dict(algorithm), indent=2, default=str), encoding="utf-8")
        export_urdf(design, folder, name, basename="robot")
        export_bom(design, folder, name, basename="bom")
        export_viewer(design, folder, name, basename="viewer")
        return name

    def update_design_metrics(self, design_id, metrics):
        """Merge more metrics into a saved design's design.json."""
        path = self.design_dir(design_id) / self.DESIGN_FILES["design"]
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("metrics", {}).update(metrics)
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

    def log_prompt(self, text, meta=None):
        """Save a prompt sent to an LLM [5.0.2]."""
        return self._write_json(self.dirs["prompts"],
                                {"prompt": text, "meta": meta or {}})

    def log_response(self, text, model=None, version=None, meta=None):
        """Save an LLM response with model/version metadata [5.0.3][5.0.5]."""
        return self._write_json(self.dirs["responses"],
                                {"response": text, "model": model,
                                 "version": version, "meta": meta or {}})

    def log_intermediate(self, name, data):
        """Save an intermediate optimizer/LLM result [5.0.4]."""
        return self._write_json(self.dirs["intermediate"], data, prefix=name)

    def _log_meta(self, data):
        return self._write_json(self.dirs["meta"], data, prefix="meta")

    def _write_json(self, folder, data, prefix="entry"):
        path = folder / f"{prefix}_{self._timestamp()}.json"
        payload = {"timestamp": datetime.now().isoformat(), **data}
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return path

    NORMALIZATION_FILE = "normalization.json"

    def save_normalization(self, max_values, objective_keys, objective_min_max, source):
        path = self.root / self.NORMALIZATION_FILE
        path.write_text(json.dumps({
            "session_id": self.session_id,
            "created": datetime.now().isoformat(),
            "source": source,
            "objectives": [{"metric": k, "direction": d}
                           for k, d in zip(objective_keys, objective_min_max)],
            "max_values": [float(v) for v in max_values],
        }, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load_normalization(cls, path):
        """A normalization.json, or the session folder that holds one."""
        path = Path(path)
        if path.is_dir():
            path = path / cls.NORMALIZATION_FILE
        return json.loads(path.read_text(encoding="utf-8"))