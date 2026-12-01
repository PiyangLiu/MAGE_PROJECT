"""Reconstruct the GERG input sample and verify its one-to-one correspondence to the evaluation."""
from pathlib import Path
import csv
import numpy as np
import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parent / 'figure_data' / 'Figure4')
base = parser.parse_args().data
with np.load(base / 'gerg_feeds.npz') as a:
    n = len(a['pressure_Pa']); seed = int(a['seed'])
    assert n == 5000 and int(a['sample_rejection_count']) == 0
    assert not bool(a['phase_labels_evaluated_at_generation'])
    np.testing.assert_array_equal(a['source_index'], np.arange(n))
    u = np.random.default_rng(seed).random((n, 4))
    lo, hi = a['pressure_bounds_Pa']
    p = lo+(hi-lo)*u[:,0]
    bounds = a['raw_composition_bounds']
    raw = bounds[:,0]+u[:,1:]*(bounds[:,1]-bounds[:,0])
    z = raw/raw.sum(axis=1,keepdims=True)
    np.testing.assert_allclose(p,a['pressure_Pa'],rtol=0,atol=1e-8)
    np.testing.assert_allclose(raw,a['raw_composition'],rtol=0,atol=5e-16)
    np.testing.assert_allclose(z,a['composition'],rtol=0,atol=5e-16)
with (base/'gerg_random.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==n
np.testing.assert_array_equal([int(r['state_index']) for r in rows],np.arange(n))
np.testing.assert_allclose([float(r['pressure_Pa']) for r in rows],p,rtol=0,atol=1e-8)
np.testing.assert_allclose([[float(r['z_'+k]) for k in ['CO2','CH4','nC4']] for r in rows],z,rtol=0,atol=5e-16)
assert all(r['phase_match']=='True' and r['mage_strict_closure']=='True' for r in rows)
beta_err=np.array([float(r['beta_absolute_error']) for r in rows if r['reference_class']=='two-phase'])
print(f'Seed {seed}; {n} feeds; {len(beta_err)} two-phase; {n} matching labels and strict closures; MAE {beta_err.mean():.12g}; P95 {np.quantile(beta_err,.95):.12g}; max {beta_err.max():.12g}')
