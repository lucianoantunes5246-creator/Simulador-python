# SI-NC - Simulador de Orbitas Relativisticas

Esta copia foi reorganizada para ficar **Python-first**. A interface principal agora esta em Dash, a logica fisica continua em Python no backend, e o frontend React antigo foi movido para uma area de legado.

## Estrutura atual

- `ui/`
  - interface Dash principal
  - `ui/dash_app.py`: layout, callbacks e graficos
  - `ui/assets/`: estilos da interface
- `backend/`
  - logica fisica, API FastAPI e testes
- `run.py`
  - ponto de entrada para abrir a interface Dash
- `legacy/frontend/`
  - frontend React/Vite antigo, mantido apenas como legado

## Rodar a interface principal

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 run.py
```

Aplicacao principal:

- Dash: `http://127.0.0.1:8050`

## Rodar somente a API backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

API:

- FastAPI: `http://127.0.0.1:8000`

## Rodar o frontend legado

```bash
cd legacy/frontend
npm install
npm run dev
```

Frontend legado:

- React/Vite: `http://127.0.0.1:5173`

## Makefile

- `make python-app`: abre a interface Dash
- `make backend`: sobe apenas a API FastAPI
- `make legacy-frontend`: sobe o frontend React legado
- `make test-backend`: roda os testes do backend

## Docker Compose

O `docker-compose.yml` manteve os servicos antigos do projeto original:

- `backend`
- `legacy-frontend`

## CI

Pipeline em `.github/workflows/ci.yml`:

- backend: instala dependencias e roda `pytest`
- legacy-frontend: roda `lint`, `test` e `build`
