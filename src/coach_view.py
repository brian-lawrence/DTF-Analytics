"""Plain-language adapter for the fictional public demo. No data or fitted models."""
import numpy as np
from src.demo_math import scenario
from src.models.threat import cell_centers, LENGTH, WIDTH, NX, NY
from src.metrics.core import probability_vector

# Court coordinates are illustrative feet, with the attack toward negative x.
LOCATIONS = {
    "Top of the arc": (-16., 0., 12.),
    "Upper wing": (-23., 15., 10.),
    "Lower wing": (-23., -15., 10.),
    "Near the basket": (-33., 0., 6.),
    "Bringing the ball up": (12., 0., 20.),
}
TACTICS = {
    "Contain the drive": 0.,
    "Guide toward the upper wing": 1.,
    "Guide toward the lower wing": -1.,
    "No added pressure": 0.,
}
PRESSURE = {"Light": .30, "Moderate": .60, "Strong": .90}
PREFERENCES = {"No wing preference": 0., "Stronger on the upper wing": 1.,
               "Stronger on the lower wing": -1.}
# Near-basket means a cell center falls within 15 ft of the attacking rim.
NEAR_RIM = np.linalg.norm(cell_centers() - [-40.75, 0.], axis=1) <= 15.


def make_coach_scenario(location, tactic, pressure, preference):
    x, y, progress = LOCATIONS[location]
    intensity = 0. if tactic == "No added pressure" else PRESSURE[pressure]
    s = scenario(x, y, progress, TACTICS[tactic], intensity, PREFERENCES[preference])
    s["start"] = (x, y)
    s["near_before"] = float(s["off"][NEAR_RIM].sum())
    s["near_after"] = float(s["def"][NEAR_RIM].sum())
    s["relative_change"] = -100 * s["funneling"]["dtf"] / s["funneling"]["oet"]
    return s


def probability_columns(probabilities):
    """Mesh for 50 square probability columns; all heights in percent."""
    probabilities = probability_vector(probabilities, NX * NY)
    gap = .40
    hx, hy = LENGTH / NX / 2 - gap, WIDTH / NY / 2 - gap
    vertices, triangles, values = [], [], []
    faces = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6),
             (0, 4, 5), (0, 5, 1), (1, 5, 6), (1, 6, 2),
             (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0)]
    for (x, y), p in zip(cell_centers(), probabilities):
        h = 100 * float(p)
        n = len(vertices)
        # Each cell has 8 vertices. Heights are probability percentages,
        # not a physical player height, speed, or scoring probability.
        vertices.extend([(x+dx, y+dy, z) for z in (0., h)
                         for dx, dy in [(-hx,-hy),(hx,-hy),(hx,hy),(-hx,hy)]])
        triangles.extend([tuple(n+i for i in f) for f in faces])
        values.extend([h] * 8)
    return np.array(vertices), np.array(triangles), np.array(values)
