"""Fictional demonstrations of DTF mathematics, never fitted to competition data."""
import numpy as np
from src.models.threat import cell_centers, LENGTH, WIDTH
from src.metrics.core import funneling, personalization

def _gaussian(center, sigma):
    d = (cell_centers() - np.asarray(center)) / np.asarray(sigma)
    z = -0.5 * (d*d).sum(axis=1)
    p = np.exp(z-z.max())
    return p/p.sum()

def scenario(x, y, progress, steering, pressure, personal_strength=0.0):
    """Make two toy distributions and a toy scoring surface; no model prediction.

    x/y and progress are feet, pressure in [0,1], steering is signed [-1,1].
    personal_strength is a fictional signed wing preference.
    """
    args = np.array([x,y,progress,steering,pressure,personal_strength],dtype=float)
    if not np.isfinite(args).all() or abs(x)>LENGTH/2 or abs(y)>WIDTH/2 or progress<0 or abs(steering)>1 or not 0<=pressure<=1 or abs(personal_strength)>1:
        raise ValueError("Invalid illustrative scenario")
    c = cell_centers()
    base = np.array([np.clip(x-progress,-LENGTH/2,LENGTH/2),y])
    changed = np.array([np.clip(base[0]+pressure*6,-LENGTH/2,LENGTH/2),
                        np.clip(y+steering*pressure*15,-WIDTH/2,WIDTH/2)])
    po = _gaussian(base,(8,6))
    pd = _gaussian(changed,(8,6))
    # Arbitrary smooth synthetic value map; *not* a learned held-out xT surface.
    dist = np.linalg.norm(c-np.array([-40.75,0.]),axis=1)
    v = .10+.95*np.exp(-dist/18)
    # Smooth hypothetical wing scoring adjustment; no actual player profile.
    right = np.exp(-((c[:,0]+22)**2/2/12**2+(c[:,1]-17)**2/2/8**2))
    left = np.exp(-((c[:,0]+22)**2/2/12**2+(c[:,1]+17)**2/2/8**2))
    personal_v = np.maximum(0,v+.16*personal_strength*(right-left))
    values = funneling(po,pd,v)
    personalized = personalization(po,pd,v,personal_v)
    return {"off":po,"def":pd,"values":v,"personal_values":personal_v,
            "funneling":values,"personalization":personalized}
