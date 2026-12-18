"""Spatial grid and time-discounted Bellman equation."""
import numpy as np
LENGTH, WIDTH = 28*3.28084, 15*3.28084
NX, NY = 10, 5

def cell_centers():
    x = -LENGTH/2 + (np.arange(NX)+.5)*LENGTH/NX
    y = -WIDTH/2 + (np.arange(NY)+.5)*WIDTH/NY
    return np.array([(a,b) for a in x for b in y])

def coordinates_to_cells(x,y):
    x,y = np.broadcast_arrays(np.asarray(x,dtype=float),np.asarray(y,dtype=float))
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Non-finite coordinates")
    gx = np.clip(np.floor((x+LENGTH/2)/LENGTH*NX),0,NX-1)
    gy = np.clip(np.floor((y+WIDTH/2)/WIDTH*NY),0,NY-1)
    return (gx*NY+gy).astype(int)

def solve_threat(matrix, rewards):
    p,r = np.asarray(matrix,dtype=float),np.asarray(rewards,dtype=float)
    if p.shape!=(50,50) or r.shape!=(50,) or not np.isfinite(p).all() or not np.isfinite(r).all() or (p<0).any() or (r<0).any():
        raise ValueError("Invalid discounted transition system")
    if (p.sum(axis=1)>1+1e-8).any() or max(abs(np.linalg.eigvals(p)))>=1:
        raise ValueError("Non-contractive transition matrix")
    return np.linalg.solve(np.eye(50)-p,r)
