PYTHON := .venv/bin/python
.PHONY: install experiment monitoring demo test serve report
install:
	python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements.lock.txt
experiment:
	SSL_CERT_FILE=$$($(PYTHON) -m certifi) $(PYTHON) experiment.py
monitoring:
	sh scripts/install_monitoring.sh
demo:
	$(PYTHON) scripts/demo.py
	$(PYTHON) scripts/verify_evidence.py
test:
	$(PYTHON) -m pytest -q
report:
	$(PYTHON) scripts/build_report.py
serve:
	$(PYTHON) server.py
