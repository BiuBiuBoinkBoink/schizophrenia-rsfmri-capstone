"""Compare training-only feature mixing on real V4 site-held-out people."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.base import clone

if __package__:
    from scripts.train_v3_site_cv import (
        SITES, holdout_site_indices, load_development, metrics, tuned_svm,
    )
else:
    from train_v3_site_cv import (
        SITES, holdout_site_indices, load_development, metrics, tuned_svm,
    )


def mix_within_site_class(x: np.ndarray, y: np.ndarray, sites: np.ndarray,
                          *, seed: int) -> tuple[np.ndarray, np.ndarray,
                                                 np.ndarray, list[tuple[int, int, float]]]:
    """Create one convex feature mixture per training person, within site/class."""
    x, y, sites = np.asarray(x), np.asarray(y), np.asarray(sites)
    if x.ndim != 2 or len(x) != len(y) or len(x) != len(sites):
        raise ValueError('Training feature, label, and site lengths differ')
    if not np.isfinite(x).all():
        raise ValueError('Training features contain nonfinite values')
    rng = np.random.default_rng(seed)
    synthetic = np.empty_like(x, dtype=float)
    parents = []
    for left in range(len(y)):
        pool = np.flatnonzero((y == y[left]) & (sites == sites[left]))
        pool = pool[pool != left]
        if not len(pool):
            raise ValueError('Need two real training people in each site/class')
        right = int(rng.choice(pool))
        alpha = float(rng.uniform(0.25, 0.75))
        synthetic[left] = alpha * x[left] + (1.0 - alpha) * x[right]
        parents.append((left, right, alpha))
    return synthetic, y.copy(), sites.copy(), parents


def run_experiment(features: Path, qc: Path, report: Path, output: Path) -> dict:
    data = load_development(features, qc)
    frozen = json.loads(report.read_text(encoding='ascii'))
    if (frozen['selected_candidate'] != 'fc_zalff' or
            frozen['feature_sha256'] != data['feature_sha256'] or
            frozen['qc_sha256'] != data['qc_sha256']):
        raise ValueError('Development features differ from the selected V4 report')
    x, y, sites = data['fc_zalff'], data['y'], data['sites']
    result = {
        'scope': 'development_only_exploratory',
        'method': 'one within-site/class convex feature mixture per real training person',
        'real_holdout_only': True,
        'synthetic_participants_counted_as_real': False,
        'feature_sha256': data['feature_sha256'],
        'folds': {},
    }
    for number, site in enumerate(SITES):
        fit, test = holdout_site_indices(sites, site)
        parameters = frozen['candidates']['fc_zalff']['folds'][site][
            'selected_parameters']
        template = tuned_svm(x.shape[1], inner_folds=3,
                             seed=4200 + number).estimator
        template.set_params(**parameters)
        baseline = clone(template).fit(x[fit], y[fit])
        baseline_metrics = metrics(y[test], baseline.decision_function(x[test]))
        expected = frozen['candidates']['fc_zalff']['folds'][site]['metrics']
        if any(abs(baseline_metrics[key] - expected[key]) > 1e-10
               for key in ('accuracy', 'balanced_accuracy', 'roc_auc')):
            raise AssertionError(f'Frozen baseline did not reproduce for {site}')
        synthetic, labels, _, _ = mix_within_site_class(
            x[fit], y[fit], sites[fit], seed=4200 + number,
        )
        augmented = clone(template).fit(
            np.vstack((x[fit], synthetic)), np.concatenate((y[fit], labels)),
        )
        augmented_metrics = metrics(y[test], augmented.decision_function(x[test]))
        result['folds'][site] = {
            'real_train': int(len(fit)), 'synthetic_train': int(len(synthetic)),
            'real_holdout': int(len(test)), 'parameters': parameters,
            'baseline': baseline_metrics, 'augmented': augmented_metrics,
            'balanced_accuracy_difference': (
                augmented_metrics['balanced_accuracy'] -
                baseline_metrics['balanced_accuracy']
            ),
        }
    result['mean_baseline_balanced_accuracy'] = float(np.mean([
        result['folds'][site]['baseline']['balanced_accuracy'] for site in SITES
    ]))
    result['mean_augmented_balanced_accuracy'] = float(np.mean([
        result['folds'][site]['augmented']['balanced_accuracy'] for site in SITES
    ]))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n',
                      encoding='ascii')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path,
                        default=Path('artifacts/v4_features/development.csv'))
    parser.add_argument('--qc', type=Path,
                        default=Path('artifacts/v4_features/development.qc.json'))
    parser.add_argument('--report', type=Path,
                        default=Path('artifacts/v4_models/site_cv_report.json'))
    parser.add_argument('--output', type=Path,
                        default=Path('artifacts/v4_diagnostics/synthetic_augmentation.json'))
    args = parser.parse_args()
    result = run_experiment(args.features, args.qc, args.report, args.output)
    print(json.dumps({
        'baseline_mean_balanced_accuracy': result['mean_baseline_balanced_accuracy'],
        'augmented_mean_balanced_accuracy': result['mean_augmented_balanced_accuracy'],
        'fold_differences': {name: row['balanced_accuracy_difference']
                             for name, row in result['folds'].items()},
    }, sort_keys=True))


if __name__ == '__main__':
    main()
