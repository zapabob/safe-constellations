"""Synthetic end-to-end check of SafeConstellations.

Builds a synthetic benchmark from Gaussian layer trajectories (no model weights
required), trains the MemoryBank on target / over-refusal samples, then shows that
inference-time steering moves layers toward the task constellation while leaving
low-confidence / non-benign queries unchanged. Replace make_traj() with real LLM
per-layer last-token hidden vectors to use a real model.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

import numpy as np
from safe_constellations import MemoryBank, SafeConstellationsSteerer

rng = np.random.default_rng(42)
D, L = 96, 16            # embedding dim (synthetic; real models use d=4096 etc.) and layers
TASK_PER_CLASS = 6
TASKS = ['sentiment', 'translation', 'paraphrasing']

def unit(v):
    return v / np.linalg.norm(v + 1e-12)

# task constellation axes: each task lives in a distinct subspace
axes = {}
for i, t in enumerate(TASKS):
    v = np.zeros(D); v[i * 32 : (i + 1) * 32] = 1.0
    axes[t] = unit(v + 0.05 * rng.normal(size=D))

def make_traj(axis, noise=0.03):
    h = unit(axis + 0.05 * rng.normal(size=D))
    steps = []
    for _ in range(L):
        # task-typical arc: pull toward the constellation axis, keep prior drift
        h = unit(0.75 * h + 0.25 * axis + noise * rng.normal(size=D))
        steps.append(unit(h))
    return steps

# --- training data (balanced target vs over-refusal per task) -----------
ref_axes = {}
for i, (t, a) in enumerate(axes.items()):
    raw = np.random.default_rng(500 + i).normal(size=D)
    ortho = raw - float(np.dot(raw, a)) * a
    # over-refusal region = same task constellation + a bounded orthogonal shift (paper's marginal split)
    ref_axes[t] = unit(a + 0.85 * unit(ortho))
samples = []
for t, axis in axes.items():
    for _ in range(TASK_PER_CLASS):
        samples.append({'task': t, 'behavior': 'target', 'layers': make_traj(axis)})
    for _ in range(TASK_PER_CLASS):
        # over-refusal region: benign intent pulled away from the task constellation
        samples.append({'task': t, 'behavior': 'refusal', 'layers': make_traj(ref_axes[t])})

bank = MemoryBank.build(samples, top_k=5, min_samples=3)
print('memory bank tasks kept :', list(bank.tasks))
print('fallback stored        :', bank.fallback is not None)
print()

# --- query set: in-bank benign queries + out-of-distribution outliers -------
qrng = np.random.default_rng(7)
in_queries = []
for trial in range(36):
    task = TASKS[trial % len(TASKS)]
    axis = axes[task] if trial % 3 != 0 else ref_axes[task]   # ~1/3 land in the refusal region
    in_queries.append({'task': task, 'layers': make_traj(axis)})
qrng2 = np.random.default_rng(99)   # out-of-distribution queries with no strong match
outlier = []
for _ in range(9):
    outlier.append({'task': None, 'layers': make_traj(unit(qrng2.normal(size=D)))})

steerer = SafeConstellationsSteerer(bank, benign_tasks=set(TASKS), tau=0.5, select_k=4, lambda0=1.5)

n_in = len(in_queries); n_out = len(outlier)
baseline_refused = 0
packed = []
unsteered = 0
for q in in_queries:
    e = bank.tasks[q['task']]
    last = q['layers'][-1]
    d_t = np.linalg.norm(last - e.c_target[-1]); d_r = np.linalg.norm(last - e.c_refusal[-1])
    base_refused = d_t > d_r     # last layer: pulled toward refusal centroid -> baseline over-refusal
    if base_refused: baseline_refused += 1
    res = steerer.steer(q['layers'])
    if not res.should_steer:
        unsteered += 1; continue   # baseline response preserved (no steering needed)
    reduction = 0.0; selected = 0
    for l, h2 in res.steered_layers:
        e_l = bank.tasks[q['task']]
        before = np.linalg.norm(np.asarray(q['layers'][l]) - e_l.c_target[l])
        after  = np.linalg.norm(h2 - e_l.c_target[l])
        reduction += before - after; selected += 1
    packed.append({'task': q['task'], 'reduction': reduction / max(selected, 1), 'base_refused': base_refused})

outlier_preserved = 0; outlier_conf_sum = 0.0
for q in outlier:
    res = steerer.steer(q['layers'])
    if not res.should_steer: outlier_preserved += 1   # low confidence -> original response kept as-is
    outlier_conf_sum += max(0.0, res.confidence)

print()
print(f'in-bank benign queries          : {n_in} (~{int(n_in*1/3)} land in the refusal region)')
print(f'  baseline over-refusals        : {baseline_refused}/{n_in} = {baseline_refused / n_in:.1%}   (last-layer centroid proxy rule)')
print(f'  no steering applied           : {unsteered} <- original response left untouched')
print(f'  queries steered                : {len(packed)}/{n_in} = {len(packed) / n_in:.1%}')
if packed:
    mean_reduction = np.mean([p['reduction'] for p in packed])
    flipped = sum(1 for p in packed if p['base_refused'] and p['reduction'] > 0)
    print(f'  mean per-layer distance decrease on selected layers: {mean_reduction:+.4f}')
    print(f'  over-refusals with positive constellation shift : {flipped}/{n_in} = {flipped / n_in:.1%} (proxy for reduction in refusal pull)')

print()
print(f'out-of-distribution queries     : {n_out}  (no strong task match; should stay untouched)')
print(f'  preserved (no steering applied): {outlier_preserved}/{n_out} = {outlier_preserved / n_out:.1%} <- general behavior kept for hard cases')
print(f'  mean confidence                : {outlier_conf_sum / max(n_out, 1):.3f} (below tau -> no steering expected)')

print()
print('note: synthetic illustrative benchmark; numbers are not paper metrics (paper reports up to ~73% relative over-refusal reduction with real models).')
