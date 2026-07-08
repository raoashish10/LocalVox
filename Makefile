.PHONY: install install-backend install-frontend venv backend frontend dev

VENV := .venv
PYTHON := $(VENV)/bin/python
UVICORN := $(VENV)/bin/uvicorn

venv:
	test -d $(VENV) || python3.10 -m venv $(VENV)

install: install-backend install-frontend

install-backend: venv
	$(VENV)/bin/pip install -r requirements.txt

install-frontend:
	cd dashboard && npm install

backend: venv
	set -a && [ -f .env ] && . ./.env; set +a; cd voice_agent && ../$(UVICORN) server:app --reload --port 8000

frontend:
	cd dashboard && npm run dev

# Run backend and frontend together; Ctrl-C stops both.
dev:
	@trap 'kill 0' EXIT; \
	$(MAKE) backend & \
	$(MAKE) frontend & \
	wait
