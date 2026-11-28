import http.client
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
import server


@pytest.fixture
def endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(server, 'REPORTS', tmp_path)
    httpd = server.ThreadingHTTPServer(('127.0.0.1', 0), server.Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    def request(method, path, body=None, headers=None):
        conn = http.client.HTTPConnection(*httpd.server_address, timeout=3)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()
    yield request, tmp_path
    httpd.shutdown()
    httpd.server_close()
    thread.join()


def test_metrics_fail_closed_on_corrupt_values(endpoint):
    request, path = endpoint
    valid = dict(f1=.8, roc_auc=.75, n=200, fairness=dict(
        demographic_parity_difference=None, equal_opportunity_difference=.1))
    for invalid in (float('nan'), float('inf'), -.1, 1.1, '0.8', True, None):
        (path/'active.json').write_text(json.dumps({**valid, 'f1': invalid}))
        assert request('GET', '/metrics')[0] == 503
    (path/'active.json').write_text(json.dumps(valid))
    status, body = request('GET', '/metrics')
    assert status == 200
    assert b'ml_f1 0.8' in body
    assert b'ml_demographic_parity_difference' not in body


@pytest.mark.parametrize('field', [
    'f1', 'roc_auc', 'n', 'demographic_parity_difference', 'equal_opportunity_difference'])
@pytest.mark.parametrize('value', [10**400, -(10**400)])
def test_oversized_numbers_return_503_and_server_recovers(endpoint, field, value):
    request, path = endpoint
    valid = dict(f1=.8, roc_auc=.75, n=200, fairness=dict(
        demographic_parity_difference=.05, equal_opportunity_difference=.1))
    invalid = {**valid, 'fairness': dict(valid['fairness'])}
    target = invalid if field in invalid else invalid['fairness']
    target[field] = value
    (path/'active.json').write_text(json.dumps(invalid))
    assert request('GET', '/metrics')[0] == 503
    (path/'active.json').write_text(json.dumps(valid))
    status, body = request('GET', '/metrics')
    assert status == 200
    assert b'ml_batch_samples 200.0' in body


def test_invalid_webhooks_are_rejected_without_saving(endpoint):
    request, path = endpoint
    assert request('POST', '/webhook', '', {'Content-Length': 'invalid'})[0] == 400
    for event in ([], {'alerts': [None]}, {'alerts': []}, {'alerts': [{'status': 'wrong', 'labels': {}}]}):
        assert request('POST', '/webhook', json.dumps(event))[0] == 400
    assert not (path/'notifications.jsonl').exists()


def test_parallel_notifications_are_delivered_as_complete_records(endpoint):
    request, path = endpoint
    def send(i):
        return request('POST', '/webhook', json.dumps({'alerts': [
            {'status': 'firing', 'labels': {'alertname': str(i)}}]}))[0]
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(send, range(12))) == [200]*12
    records = [json.loads(line) for line in (path/'notifications.jsonl').read_text().splitlines()]
    assert {r['payload']['alerts'][0]['labels']['alertname'] for r in records} == {str(i) for i in range(12)}
