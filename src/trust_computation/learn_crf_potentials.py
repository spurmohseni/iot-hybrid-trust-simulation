"""Offline learning of horizontal-CRF node potentials.

STATUS AND LIMITS — READ BEFORE USING
=====================================

1. NOT a CRF trainer.
   Despite the name, this module does **not** fit a conditional random field.
   It fits a plain ``LogisticRegression`` over per-device summary features and
   calls the resulting coefficients "potentials". There is no partition
   function, no CRF log-likelihood, and no structured inference. The output is
   a linear score in log-odds space, not a set of CRF factors.

2. Gated and OFF by default.
   Callers must set ``LEARN_CRF=1`` in the environment. Neither S1 nor S3
   invokes it otherwise (see ``horizontal_only.py`` and ``joint_trust.py``).

5. Ill-posed in the in-scope configuration.
   The label array is ``labels_adversary``. With no adversary devices (the
   Manuscript #3 scope), ``adversary_indices`` is empty and the label vector is
   **all zeros** — a single class. ``LogisticRegression`` raises
   ``ValueError: This solver needs samples of at least 2 classes`` for that,
   so enabling ``LEARN_CRF=1`` in-scope produces a caught warning and no model.
   This is why the switch is off: not as an optimisation, but because there is
   no valid label source in scope.

4. Output is a report, not a runtime input.
   The learned ``weights`` / ``intercept`` are written to
   ``results/models/<model_name>.json`` and returned. Nothing in the trust
   pipeline reads them back; the trust computation continues to use its
   hand-tuned update rule. The only consumer is ``analysis/tests/tests_smoke.py``,
   which prints the top-5 weights if the file happens to exist.

5. Sanctioned use (per R1).
   ``10-Phase4A.1_Revised_Specification_R1.md`` §2.8 permits **offline**
   parameter learning with cross-validation and disclosure, and **prohibits
   runtime labels**. To make this module legitimate you would need:
     * an offline label source that is not the simulator's cohort label
       (e.g. "did the device's recent outcomes meet its service obligation?"),
     * a cross-validated fit,
     * a leakage test before any campaign,
     * and a load path that actually feeds the potentials into the CRF.

None of those exist yet. Treat this module as **reference / future work**.
"""

import os
import json
import logging
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import load_evidence_defaults

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('CRFLearning')

logger.warning(
    "learn_crf_potentials is OFF by default and is NOT a CRF trainer "
    "(logistic regression on device summaries). In-scope it is also ill-posed: "
    "the adversary label vector is empty, yielding a single class. "
    "See the module docstring."
)


def _build_adjacency_from_trust_matrix(trust_matrix: np.ndarray, k_neighbors: int = 10) -> np.ndarray:
    n = trust_matrix.shape[0]
    adj = np.zeros((n, n), dtype=int)
    for i in range(n):
        idx = np.argsort(trust_matrix[i])[::-1]
        for j in idx[:k_neighbors+1]:  # include top-k (skip self below)
            if j != i:
                adj[i, j] = 1
                adj[j, i] = 1
    return adj


def _extract_device_features(device_data: List[Dict[str, Any]], evidence_defaults=None) -> pd.DataFrame:
    ed = evidence_defaults or load_evidence_defaults()
    rows = []
    for d in device_data:
        rows.append({
            'device_id': d.get('device_id'),
            'reliability': float(ed.resolve('device', 'reliability', d, context='CRF feature')),
            'inv_latency': 1.0 / (float(ed.resolve('device', 'latency', d, context='CRF feature')) + 1.0),
            'succ_rate': 1.0 - float(ed.resolve('device', 'packet_loss', d, context='CRF feature')) / 100.0,
            'signal_norm': (float(ed.resolve('device', 'signal_strength', d, context='CRF feature')) + 100.0) / 30.0
        })
    return pd.DataFrame(rows)


def _summarize_trust_series(trust_ts: np.ndarray) -> pd.DataFrame:
    # trust_ts: [time_steps x num_devices]
    T, N = trust_ts.shape
    t = np.arange(T)
    final = trust_ts[-1]
    mean = trust_ts.mean(axis=0)
    var = trust_ts.var(axis=0)
    slopes = []
    for i in range(N):
        z = np.polyfit(t, trust_ts[:, i], 1)
        slopes.append(z[0])
    return pd.DataFrame({
        'final_trust': final,
        'mean_trust': mean,
        'var_trust': var,
        'slope_trust': np.array(slopes)
    })


def learn_node_potentials(
    trust_evolution: np.ndarray,
    device_data: List[Dict[str, Any]],
    trust_matrix: Optional[np.ndarray],
    labels_adversary: np.ndarray,
    out_dir: str = 'results/models',
    model_name: str = 'crf_node_potentials_S1',
    evidence_defaults=None,
) -> Dict[str, Any]:
    """
    Learn node-level potentials (weights) via logistic regression with neighbor-aggregated features.

    labels_adversary: boolean array of length N where True means adversary.
    We model P(y_i=adversary | features) using summary features + neighbor aggregates.
    """
    T, N = trust_evolution.shape
    if labels_adversary.shape[0] != N:
        raise ValueError("labels_adversary length mismatch")

    # Fail loudly rather than letting sklearn raise a cryptic single-class error.
    # In the in-scope configuration (no adversary devices) this label vector is
    # all zeros, so learning is ill-posed by construction.
    n_pos = int(np.count_nonzero(labels_adversary))
    n_neg = int(N - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            "Cannot learn CRF node potentials: the label vector is single-class "
            f"({n_pos} positive, {n_neg} negative). In-scope runs have no "
            "adversary devices, so there is no valid label source. This module "
            "is reference/future work (see module docstring) and is disabled "
            "by default via LEARN_CRF=0."
        )

    logger.warning(
        "Fitting a logistic-regression SURROGATE for CRF node potentials "
        "(not a real CRF fit): %d positive / %d negative labels.",
        n_pos, n_neg,
    )

    ed = evidence_defaults or load_evidence_defaults()
    node_feats = _extract_device_features(device_data, ed).reset_index(drop=True)
    trust_summary = _summarize_trust_series(trust_evolution).reset_index(drop=True)

    if trust_matrix is None:
        # Build from correlations of trust as a fallback
        corr = np.corrcoef(trust_evolution.T)
        # Convert to similarity in [0,1]
        sim = (corr + 1.0) / 2.0
        trust_matrix = sim
    adj = _build_adjacency_from_trust_matrix(trust_matrix, k_neighbors=10)

    # Neighbor aggregates on trust summary (exclude self)
    deg = adj.sum(axis=1) + 1e-9
    neigh_mean_final = (adj * trust_summary['final_trust'].values).sum(axis=1) / deg
    neigh_mean_var = (adj * trust_summary['var_trust'].values).sum(axis=1) / deg
    neigh_mean_slope = (adj * trust_summary['slope_trust'].values).sum(axis=1) / deg

    X = pd.concat([
        node_feats[['reliability', 'inv_latency', 'succ_rate', 'signal_norm']],
        trust_summary[['final_trust', 'mean_trust', 'var_trust', 'slope_trust']],
        pd.DataFrame({
            'neigh_final': neigh_mean_final,
            'neigh_var': neigh_mean_var,
            'neigh_slope': neigh_mean_slope
        })
    ], axis=1)

    y = labels_adversary.astype(int)

    pipe = Pipeline([
        ('scaler', StandardScaler(with_mean=True, with_std=True)),
        ('clf', LogisticRegression(max_iter=1000, class_weight='balanced'))
    ])
    pipe.fit(X.values, y)
    clf = pipe.named_steps['clf']

    weights = dict(zip(X.columns.tolist(), clf.coef_[0].astype(float)))
    intercept = float(clf.intercept_[0])
    y_pred = pipe.predict(X.values)
    report = classification_report(y, y_pred, output_dict=True)

    out = {
        'features': X.columns.tolist(),
        'weights': weights,
        'intercept': intercept,
        'report': report
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(out_dir) / f'{model_name}.json'
    out_path.write_text(json.dumps(out, indent=2), encoding='utf-8')
    logger.info(f"CRF node potentials learned and saved to {out_path}")
    return out


