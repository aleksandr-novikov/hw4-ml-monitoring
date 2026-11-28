"""Check experiment separation and real monitoring evidence after make demo."""
import json
from pathlib import Path

reports = Path(__file__).resolve().parents[1] / 'reports'
def read(name):
    return json.loads((reports / name).read_text())

ids = read('split_ids.json')
train, ref, current = (set(ids[k]) for k in ('train', 'reference', 'baseline'))
assert (len(train), len(ref), len(current)) == (600, 200, 200)
assert not (train & ref or train & current or ref & current)
assert len(train | ref | current) == 1000
scenarios = read('summary.json')['scenarios']
assert scenarios['baseline']['f1'] > .70 > scenarios['stress']['f1']
for filename, expected in [('prometheus_baseline.json', 'baseline'),
                           ('prometheus_recovered.json', 'baseline')]:
    measured = float(read(filename)['data']['result'][0]['value'][1])
    assert abs(measured - scenarios[expected]['f1']) < 1e-10
for status in ('firing', 'resolved'):
    messages = read(f'received_{status}.json')
    assert any(a['status'] == status and a['labels']['alertname'] == 'ModelF1BelowThreshold'
               for m in messages for a in m['payload']['alerts'])
assert any(a['state'] == 'firing' and a['labels']['alertname'] == 'ModelF1BelowThreshold'
           for a in read('prometheus_firing.json')['data']['alerts'])
print('Verified: disjoint data, measured F1, firing delivery, recovery delivery')
