"""Self-contained 3D coaching illustrations for the public synthetic demo."""
import json
from pathlib import Path
import numpy as np
from src.models.threat import cell_centers, LENGTH, WIDTH, NX, NY
from src.metrics.core import probability_vector
from src.coach_view import NEAR_RIM

def animation_payload(s, tactic, pressure):
    """Use the same toy probabilities as the dashboard, not invented forecast paths."""
    centers = cell_centers()
    off = probability_vector(s["off"], NX * NY)
    deff = probability_vector(s["def"], NX * NY)
    def panel(p, label):
        return {
            "label": label,
            "probabilities": p.tolist(),
            "end": (p @ centers).tolist(),
            "near": float(p[NEAR_RIM].sum()),
            "threat": float(p @ s["values"]),
        }
    return {
        "length": float(LENGTH), "width": float(WIDTH),
        "nx": NX, "ny": NY,
        "start": list(s["start"]), "centers": centers.tolist(),
        "nearCells": NEAR_RIM.tolist(), "peak": float(max(off.max(), deff.max())),
        "tactic": tactic, "pressure": pressure,
        "showDefender": tactic != "No added pressure",
        "panels": [panel(off, "Offense-only illustration"), panel(deff, "With defensive tactic")],
    }

def render_animation_html(s, tactic, pressure):
    data = json.dumps(animation_payload(s, tactic, pressure), allow_nan=False)
    # Escape HTML-sensitive characters even though labels come from fixed presets.
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return Path(__file__).with_name("coach_animation.html").read_text(encoding="utf-8").replace("__SCENARIO_JSON__", data)
