"""Finite-support Massieu branches and stratified initialization."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial import cKDTree

R = 8.31446261815324
ROOT = Path(__file__).resolve().parent
def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')

@dataclass
class Library:
    eta: np.ndarray
    phi: np.ndarray
    q: np.ndarray
    boundary: np.ndarray

    def subset(self, ids):
        return Library(self.eta[ids], self.phi[ids], self.q[ids], self.boundary[ids])

    def planes(self, e):
        return e @ self.q.T + (self.phi - (self.eta*self.q).sum(1))

def fields(lib, e, tau, weights=False):
    plane = lib.planes(e)
    high = plane.max(1)
    w = np.exp((plane-high[:,None])/tau)
    total = w.sum(1)
    w /= total[:,None]
    out = (high + tau*np.log(total/len(lib.phi)), w@lib.q)
    return (*out, w) if weights else out

def initial(lib, count):
    coord=(lib.eta-lib.eta.mean(0))/np.where(np.ptp(lib.eta,axis=0)>1e-12,lib.eta.std(0).clip(1e-14),1.)
    dist=np.full(len(coord),np.inf)
    ids=[]
    used=np.zeros(len(coord),bool)
    strata=np.unique(lib.boundary)
    for k in range(count):
        s=strata[k%len(strata)] if len(strata)==1 else (True if k%5!=4 else False)
        allowed=~used & (lib.boundary==s)
        if not allowed.any(): allowed=~used
        j=int(np.argmax(np.where(allowed,dist,-1))) if k else int(np.argmin(np.where(allowed,np.linalg.norm(coord,axis=1),np.inf)))
        ids.append(j)
        used[j]=True
        dist=np.minimum(dist,np.sum((coord-coord[j])**2,axis=1))
    return np.array(ids)
