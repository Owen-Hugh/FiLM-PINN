"""Check repeat consistency, matched physics, and protected source integrity."""
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
rows = json.loads((HERE/'all_runs.json').read_text())
protocol = json.loads((HERE/'protocol.json').read_text())
micro = json.loads((HERE/'microbench.json').read_text())
assert len(rows) == 12
for method in ('full','rebuild_operators','polar_parameters','no_local_search'):
    subset = [r for r in rows if r['variant'] == method]
    assert sorted(r['repeat'] for r in subset) == [1,2,3]
    assert all(r['initial'] == [0.,0.,.25,.25,0.] for r in subset)
    for row in subset[1:]:
        for key in ('theta','geometry','boundary_l2','field_l2','common_nodes'):
            np.testing.assert_allclose(row[key],subset[0][key],rtol=1.e-10,atol=1.e-12)
for rep in (1,2,3):
    with np.load(HERE/f'runs/full/{rep}/prediction.npz') as a:
        with np.load(HERE/f'runs/rebuild_operators/{rep}/prediction.npz') as b:
            np.testing.assert_allclose(a['theta'],b['theta'],rtol=0,atol=1.e-12)
            np.testing.assert_allclose(a['u'],b['u'],rtol=1.e-10,atol=1.e-12)
assert micro['max_full_field_relative_difference'] < 1.e-7
assert micro['flip_relative_difference'] < 1.e-5
for file, expected in protocol['source_hashes'].items():
    assert hashlib.sha256(Path(file).read_bytes()).hexdigest() == expected, file
result = dict(passed=True,runs=12,checks=['default-circle initialization',
              'three deterministic repeats per variant','same-field reuse ablation',
              'condensation equivalence','rank-three response equivalence','production source unchanged'])
(HERE/'verification.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
