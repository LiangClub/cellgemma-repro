# OncoPilot Computational Oncology Platform

This repository contains the OncoPilot research application. The frontend is a
production-quality scientific SaaS prototype; model inference remains a later
backend milestone.

## What we are building

Think of a cell as a tiny factory and genes as switches controlling that factory. A drug may turn some switches up and others down. CellGemma predicts those possible changes.

The first product will let a researcher select two or more drugs and compare their predicted effects on one fixed lung-cancer cell line called **A549**.

The application is for research only. It does not prove that a drug works or that it is safe.

## Current milestone

The completed frontend prototype provides:

- Next.js App Router, TypeScript, Tailwind CSS, shadcn-style components, Lucide
  icons, and Recharts;
- a persistent research workspace with responsive navigation;
- dashboard, experiments, dataset library, gene explorer, documentation, and
  settings pages;
- a validated four-step experiment configuration workflow;
- interactive demonstration charts, sortable gene tables, search, filters, and
  CSV export;
- explicit demonstration labels so simulated results cannot be confused with
  real CellGemma inference;
- a FastAPI backend;
- PostgreSQL for application records;
- Redis for future background model jobs;
- Docker Compose for local development;
- a backend health endpoint and test;
- database-backed APIs to create, list, and read experiment configurations;
- frontend and backend Docker services that can be started independently.

CellGemma inference is intentionally not connected yet. First we verify that the application foundation works.

The first model run happens in Google Colab so the model weights are not
downloaded to the developer's Mac. See
[`docs/first-cloud-prediction.md`](docs/first-cloud-prediction.md).

## Quick start

1. Copy the environment file:

   ```bash
   cp .env.example .env
   ```

2. Start only the frontend while frontend development is in progress:

   ```bash
   docker compose up --build frontend
   ```

   This command does not build or start the Python backend.

3. Open:

   - Frontend: <http://localhost:5173>
   - Backend health: <http://localhost:8000/api/health>
   - Backend documentation: <http://localhost:8000/docs>

   In the API documentation, expand **experiments** to try creating and reading
   a saved experiment configuration. Saving a configuration does not run
   CellGemma and does not create scientific results.

4. Stop the services:

   ```bash
   docker compose down
   ```

## Run backend tests

```bash
docker compose run --rm backend pytest
```

## Start the backend milestone

```bash
docker compose up --build backend
```

Docker Compose will also start PostgreSQL and Redis because the backend depends
on them. It will not download or run CellGemma.

## Repository structure

```text
cellgemma-platform/
├── backend/       FastAPI application and tests
├── frontend/      Next.js OncoPilot application
├── docs/          Architecture and product decisions
└── docker-compose.yml
```

## MVP scope

- Model: `google/cellgemma-e4b`
- Dataset: `tahoebio/Tahoe-100M`
- Decoder: `tahoe`
- Cell line: A549 (`CVCL_0023`)
- Control: `DMSO_TF`
- First panel: 12 single drugs
- No fine-tuning, drug combinations, patient data, or clinical claims


