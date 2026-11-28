"""Local metrics endpoint and actual Alertmanager webhook receiver."""
import json
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from prometheus_client import CollectorRegistry, Gauge, generate_latest
ROOT=Path(__file__).resolve().parent
REPORTS=ROOT/'reports'

class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs): super().__init__(*args,directory=str(REPORTS),**kwargs)
    def do_GET(self):
        if self.path=='/metrics':
            try:
                active=json.loads((REPORTS/'active.json').read_text())
                registry=CollectorRegistry()
                for name in ('f1','roc_auc'):
                    Gauge('ml_'+name,'Measured '+name,registry=registry).set(active[name])
                for metric in ('demographic_parity_difference','equal_opportunity_difference'):
                    value=active['fairness'][metric]
                    if value is not None: Gauge('ml_'+metric,metric,registry=registry).set(value)
                Gauge('ml_batch_samples','Number of labelled evaluation rows',registry=registry).set(active['n'])
                payload=generate_latest(registry)
                self.send_response(200); self.send_header('Content-Type','text/plain; version=0.0.4'); self.end_headers(); self.wfile.write(payload)
            except (OSError,ValueError,KeyError): self.send_error(503,'Metrics unavailable')
        else: super().do_GET()
    def do_POST(self):
        if self.path!='/webhook': self.send_error(404); return
        length=int(self.headers.get('Content-Length',0))
        if not 0<length<=1_000_000: self.send_error(413); return
        try:
            event=json.loads(self.rfile.read(length))
            if not isinstance(event.get('alerts'),list): raise ValueError()
        except (ValueError,AttributeError): self.send_error(400); return
        record={'received_at':datetime.now(timezone.utc).isoformat(),'payload':event}
        with (REPORTS/'notifications.jsonl').open('a') as f: f.write(json.dumps(record,ensure_ascii=False)+'\n')
        print('NOTIFICATION RECEIVED:',event.get('status'),[a.get('labels') for a in event['alerts']],flush=True)
        self.send_response(200); self.end_headers(); self.wfile.write(b'ok')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--host',default='127.0.0.1'); args=parser.parse_args()
    ThreadingHTTPServer((args.host,18080),Handler).serve_forever()
