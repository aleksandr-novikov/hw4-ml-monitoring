import pytest
from experiment import fairness

def test_fairness_known_confusion_matrices():
    result=fairness([1,0,1,0],[1,0,1,1],['female','female','male','male'])
    assert result['demographic_parity_difference']==.5
    assert result['equal_opportunity_difference']==0
    assert result['female']['fpr']==0
    assert result['male']['fpr']==1

def test_missing_positive_group_is_not_reported_as_zero_error():
    result=fairness([0,0,1,0],[0,0,1,0],['female','female','male','male'])
    assert result['female']['tpr'] is None
    assert result['equal_opportunity_difference'] is None


def test_rerun_archives_old_evidence(tmp_path, monkeypatch):
    import experiment
    monkeypatch.setattr(experiment, 'ROOT', tmp_path)
    reports = tmp_path/'reports'
    reports.mkdir()
    (reports/'.gitkeep').touch()
    for name in ('active.json', 'received_firing.json', 'index.html'):
        (reports/name).write_text('old result')
    experiment.archive_reports()
    assert [p.name for p in reports.iterdir()] == ['.gitkeep']
    archives = list((tmp_path/'runtime').iterdir())
    assert len(archives) == 1
    assert (archives[0]/'received_firing.json').read_text() == 'old result'
