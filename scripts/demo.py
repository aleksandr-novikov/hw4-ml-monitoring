"""Run real local Prometheus -> Alertmanager -> webhook cycle and retain evidence."""
import json, os, socket, subprocess, sys, time, urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def get(url):
    with urllib.request.urlopen(url,timeout=3) as r: return json.load(r)

def wait_for(predicate,timeout=90):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        try:
            value=predicate()
            if value: return value
        except (OSError,ValueError): pass
        time.sleep(2)
    raise TimeoutError('Expected monitoring state not reached')

def notifications(status):
    path=ROOT/'reports/notifications.jsonl'
    if not path.exists(): return []
    return [x for x in map(json.loads,path.read_text().splitlines())
        if any(a.get('status')==status and a.get('labels',{}).get('alertname')=='ModelF1BelowThreshold'
               for a in x['payload']['alerts'])]

def save(name,data):
    (ROOT/'reports'/name).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')

if __name__=='__main__':
    os.chdir(ROOT)
    for port in (18080,19090,19093):
        with socket.socket() as s:
            if s.connect_ex(('127.0.0.1',port))==0: raise SystemExit(f'Port {port} already in use; no processes changed')
    runtime=ROOT/'runtime'/str(time.time_ns()); runtime.mkdir(parents=True)
    # Remove stale success artifacts from the current result set, preserving them.
    for name in ('notifications.jsonl','prometheus_baseline.json','prometheus_firing.json',
                 'prometheus_recovered.json','received_firing.json','received_resolved.json',
                 'index.html'):
        previous=ROOT/'reports'/name
        if previous.exists(): previous.rename(runtime/name)
    subprocess.run([sys.executable,'experiment.py','--activate','baseline'],check=True)
    commands=[
        [sys.executable,'-u','server.py'],
        [str(ROOT/'.tools/alertmanager-0.28.1.darwin-arm64/alertmanager'),'--config.file=monitoring/alertmanager.yml','--web.listen-address=127.0.0.1:19093','--cluster.listen-address=','--storage.path='+str(runtime/'alertmanager')],
        [str(ROOT/'.tools/prometheus-3.5.0.darwin-arm64/prometheus'),'--config.file=monitoring/prometheus.yml','--web.listen-address=127.0.0.1:19090','--storage.tsdb.path='+str(runtime/'prometheus')]]
    processes=[]; logs=[]
    try:
        for i,cmd in enumerate(commands):
            log=(runtime/f'service-{i}.log').open('w'); logs.append(log)
            processes.append(subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT))
        wait_for(lambda:get('http://127.0.0.1:19090/api/v1/query?query=ml_f1')['data']['result'])
        save('prometheus_baseline.json',get('http://127.0.0.1:19090/api/v1/query?query=ml_f1'))
        print('Baseline scraped; injecting stress',flush=True)
        subprocess.run([sys.executable,'experiment.py','--activate','stress'],check=True)
        firing=wait_for(lambda:notifications('firing'))
        save('prometheus_firing.json',get('http://127.0.0.1:19090/api/v1/alerts'))
        save('received_firing.json',firing)
        print('Actual firing notification received',flush=True)
        subprocess.run([sys.executable,'experiment.py','--activate','baseline'],check=True)
        resolved=wait_for(lambda:notifications('resolved'))
        save('received_resolved.json',resolved)
        save('prometheus_recovered.json',get('http://127.0.0.1:19090/api/v1/query?query=ml_f1'))
        print('Actual recovery notification received',flush=True)
    finally:
        for p in reversed(processes): p.terminate()
        for p in processes:
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
        for log in logs: log.close()
        # An interrupted stress run must not leave the exporter in stress mode.
        subprocess.run([sys.executable,'experiment.py','--activate','baseline'],check=True)
