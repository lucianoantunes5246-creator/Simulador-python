.PHONY: up down logs backend frontend legacy-frontend test-backend python-app

up:
	docker compose up --build

down:
	docker compose down

logs:
	docker compose logs -f

backend:
	cd backend && python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt && uvicorn app.main:app --reload

frontend: legacy-frontend

legacy-frontend:
	cd legacy/frontend && npm ci && npm run dev

test-backend:
	cd backend && . .venv/bin/activate && pip install -r requirements-dev.txt && pytest -q

python-app:
	python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt && python3 run.py
