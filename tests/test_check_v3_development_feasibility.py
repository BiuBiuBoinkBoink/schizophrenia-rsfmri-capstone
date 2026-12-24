"""A partial development run can prove the fixed site/class gate impossible."""

from __future__ import annotations

import json

import pytest

from scripts.check_v3_development_feasibility import check_feasibility


def make_inputs(tmp_path):
    subjects = [
        {'cohort': 'cobre', 'role': 'development', 'eligibility': 'eligible',
         'subject_id': f'C{i}', 'diagnosis': 'schizophrenia'}
        for i in range(3)
    ] + [
        {'cohort': 'cobre', 'role': 'development', 'eligibility': 'eligible',
         'subject_id': f'H{i}', 'diagnosis': 'healthy_control'}
        for i in range(3)
    ]
    inventory = tmp_path / 'inventory.json'
    inventory.write_text(json.dumps({'subjects': subjects}), encoding='ascii')
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps({
        'subjects': [{'stage_id': 'cobre_' + x['subject_id']} for x in subjects],
        'batches': [{'batch_id': 'batch_0001', 'stage_ids': ['cobre_C0', 'cobre_C1']}],
    }), encoding='ascii')
    qc = tmp_path / 'batch_0001.qc.json'
    qc.write_text(json.dumps({
        'records': [
            {'stage_id': 'cobre_C0', 'reasons': ['high_fd_over_20_percent']},
            {'stage_id': 'cobre_C1', 'reasons': ['high_fd_over_20_percent']},
        ], 'eligible_count': 0, 'excluded_count': 2,
    }), encoding='ascii')
    return inventory, plan, qc


def test_partial_exclusions_can_make_minimum_mathematically_impossible(tmp_path):
    inventory, plan, qc = make_inputs(tmp_path)
    result = check_feasibility(inventory, plan, [qc], minimum=2)
    assert result['status'] == 'provably_infeasible_partial_run'
    assert result['counts']['cobre']['schizophrenia']['maximum_final'] == 1
    assert result['counts']['cobre']['schizophrenia']['excluded'] == 2


def test_qc_ids_must_match_the_planned_batch(tmp_path):
    inventory, plan, qc = make_inputs(tmp_path)
    data = json.loads(qc.read_text())
    data['records'][1]['stage_id'] = 'cobre_UNKNOWN'
    qc.write_text(json.dumps(data), encoding='ascii')
    with pytest.raises(ValueError, match='planned'):
        check_feasibility(inventory, plan, [qc], minimum=2)
