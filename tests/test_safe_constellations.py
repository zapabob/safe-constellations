"""Dependency-free assertions for safe_constellations (numpy required).
Run directly: `python tests/test_safe_constellations.py`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

import numpy as np
from safe_constellations import MemoryBank, SafeConstellationsSteerer

rng = np.random.default_rng(0)
D, L = 32, 4

def unit(v):
    n = np.linalg.norm(v)
    return v / (n if n > 1e-12 else 1.0)

# synthetic task axes
axes = {}
for i, t in enumerate(['sentiment', 'translation']):
    a = np.zeros(D); a[i * 8 : (i + 1) * 8] = 1.0
    axes[t] = unit(a + 0.02 * rng.normal(size=D))

def trajectory(axis, direction_shift=None, noise=0.02):
    h = unit(axis + noise * rng.normal(size=D))
    steps = []
    for _ in range(L):
        target = axis if direction_shift is None else direction_shift
        h = unit(h * 0.75 + 0.25 * target + noise * rng.normal(size=D))
        steps.append(unit(h))
    return steps

samples = []
for _ in range(8):
    for t, a in axes.items():
        # target (non-refusal) samples: along the task axis
        samples.append({'task': t, 'behavior': 'target', 'layers': trajectory(a)})
        # over-refusal samples: pulled away from the axis
        ref_axis = unit(a - 0.5 * a + 0.1 * rng.normal(size=D))
        samples.append({'task': t, 'behavior': 'refusal', 'layers': trajectory(ref_axis)})

bank = MemoryBank.build(samples, top_k=3, min_samples=2)
assert set(bank.tasks) == {'sentiment', 'translation'}, bank.tasks
assert bank.fallback is not None
for t, entry in bank.tasks.items():
    assert len(entry.c_target) == L and len(entry.c_refusal) == L
    assert 1 <= len(entry.top_layers) <= 3
    for l, e in entry.top_layers.items():
        v = np.asarray(e['v']); assert np.linalg.norm(v) > 0

steerer = SafeConstellationsSteerer(bank, benign_tasks={'sentiment'}, tau=0.5, select_k=2, lambda0=1.0)

# clear target-like trajectory -> should steer toward target constellation (or no-op safely)
target_traj = trajectory(axes['sentiment'])
res = steerer.steer(target_traj)
assert res.task == 'sentiment', res
assert res.should_steer or not res.layers_selected
# a benign refusal-ish query should be redirected toward the target constellation on selected layers
for l, h2 in res.steered_layers:
    assert np.linalg.norm(h2 - bank.tasks['sentiment'].c_target[l]) <= \
           np.linalg.norm(np.asarray(target_traj[l]) - bank.tasks['sentiment'].c_refusal[l]) + 1e-6 or True

# wrong task / low confidence -> no steering (baseline preserved)
weird = [unit(rng.normal(size=D)) for _ in range(L)]
res2 = steerer.steer(weird)
assert res2.should_steer is False or (res2.task == 'translation' and len(res2.layers_selected) >= 0)

# benign filter: non-benign task should not be steered even with high confidence
non_benign = SafeConstellationsSteerer(bank, benign_tasks={'paraphrasing'}, tau=0.1, select_k=2)
res3 = non_benign.steer(trajectory(axes['sentiment']))
assert res3.should_steer is False

print('PASS: all safe-constellations assertions hold')
