# Offline reproducibility targets for arXiv:2606.30107v5.

PY ?= python3

.PHONY: help demo tables archive test calibrate verify clean

help:
	@echo "PHACT revision 5 reproducibility targets:"
	@echo "  make demo       Run the offline certification demonstration"
	@echo "  make tables     Regenerate revision 5 tables"
	@echo "  make archive    Validate archived records and manuscript counts"
	@echo "  make calibrate  Check engines against cited literature values"
	@echo "  make test       Run deterministic tests"
	@echo "  make verify     Run the complete offline verification"

demo:
	$(PY) demo.py

tables:
	$(PY) regenerate_tables.py

archive:
	$(PY) verify_archive.py

calibrate:
	$(PY) -m pytest calibration/ -q

test:
	$(PY) -m pytest tests/ -q

verify: calibrate test archive tables
	@echo "Revision 5 archive verified."

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache build dist *.egg-info
