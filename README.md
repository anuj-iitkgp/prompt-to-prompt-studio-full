# Reveal — a Prompt-to-Prompt Studio

A production web application built around Google's [**Prompt-to-Prompt**](https://github.com/google/prompt-to-prompt)
(Hertz et al., 2022) cross-attention image-editing algorithm. The original
algorithm is unmodified in spirit — see [`prompt_to_prompt/ATTRIBUTION.md`](./prompt_to_prompt/ATTRIBUTION.md)
for exactly what changed (packaging and diffusers-API compatibility) and
what didn't (the math).

> Change one word in a prompt — *"a red sports car"* → *"a blue sports car"*
> — and only what that word touches changes in the image. Composition,
> pose, and lighting stay where they were.

---

## Table of contents

- [Architecture](#architecture)
- [Folder structure](#folder-structure)
- [Requirements](#requirements)
- [Installation (local dev)](#installation-local-dev)
- [Docker setup](#docker-setup)
- [API documentation](#api-documentation)
- [Screenshots](#screenshots)
- [Deployment guide](#deployment-guide)
- [Future improvements](#future-improvements)
- [License & attribution](#license--attribution)

---

## Architecture

```mermaid
flowchart LR
    subgraph Client["Browser"]
        UI["Next.js UI\n(Generate / Edit / Gallery / History / Settings)"]
    end

    subgraph Frontend["frontend/ (Next.js, Docker: node:22-slim)"]
        NextServer["Next.js server\n(rewrites /api/backend/* and /static/*)"]
    end

    subgraph Backend["backend/ (FastAPI, Docker: python:3.11-slim)"]
        API["API routes\n/generate /edit /upload /history /health"]
        Services["services/\neditor_service · storage_service · history_service"]
        DB[("SQLite / Postgres\nhistory table")]
        Files[("storage/\ngenerated + uploads")]
    end

    subgraph Engine["prompt_to_prompt/ (unmodified algorithm)"]
        Editor["editor.py\nPromptToPromptEditor"]
        Attention["attention.py\nAttentionStore / Replace / Refine / Reweight"]
        Pipeline["pipeline.py\nP2PAttnProcessor + diffusion loop"]
        SD["diffusers StableDiffusionPipeline\n(CUDA / MPS / CPU)"]
    end

    UI -->|fetch| NextServer
    NextServer -->|proxy| API
    API --> Services
    Services --> Editor
    Editor --> Attention
    Editor --> Pipeline
    Pipeline --> SD
    Services --> DB
    Services --> Files
```

**Why it's split this way:** `prompt_to_prompt/` never imports anything
from `backend/` — it's a standalone, pip-installable package that works
identically in a notebook, a script, or a server. `backend/` never imports
anything from `frontend/` — the API is a complete product on its own
(`/docs` gives you a working Swagger UI with zero frontend code running).
Each layer can be tested, versioned, and replaced independently.

---

## Folder structure

```
project/
├── prompt_to_prompt/          # The algorithm — modularized, dependency-modernized
│   ├── attention.py           #   AttentionControl/Store/Replace/Refine/Reweight, LocalBlend
│   ├── pipeline.py            #   P2PAttnProcessor, diffusion_step, text2image_ldm_stable
│   ├── tokenizer.py           #   get_word_inds, get_time_words_attention_alpha
│   ├── seq_aligner.py         #   byte-identical copy of the original file
│   ├── editor.py              #   PromptToPromptEditor - the backend's entry point
│   ├── utils.py                #  view_images / text_under_image (Pillow, not cv2/IPython)
│   ├── ATTRIBUTION.md          #  exactly what changed vs. the original notebook, and why
│   └── pyproject.toml
│
├── prompt-to-prompt/           # The ORIGINAL Google repo, untouched (git clone)
│
├── backend/                    # FastAPI service
│   ├── app/
│   │   ├── main.py             #  app wiring: lifespan, CORS, static mount, routers
│   │   ├── config.py           #  env-driven settings
│   │   ├── api/                #  health.py generate.py edit.py upload.py history.py
│   │   ├── services/           #  editor_service · storage_service · history_service
│   │   ├── models/             #  database.py (SQLAlchemy) · db_models.py · schemas.py (Pydantic)
│   │   └── utils/              #  image_utils.py
│   ├── requirements.txt
│   └── Dockerfile
│
├── frontend/                   # Next.js (App Router) + Tailwind + shadcn/ui-style components
│   ├── app/                    #  page.tsx (Home) · generate/ · edit/ · gallery/ · history/ · settings/
│   ├── components/             #  nav.tsx · compare-slider.tsx · image-card.tsx · ui/*
│   ├── lib/                    #  api.ts (typed client) · utils.ts
│   └── Dockerfile
│
├── docker-compose.yml
├── .env.example
└── README.md                   # you are here
```

---

## Requirements

**Local development:**
- Python 3.11+
- Node.js 22+
- ~10 GB disk for model weights (Stable Diffusion v1.4/v1.5/2.1)
- A CUDA GPU (recommended, ~8GB+ VRAM) or Apple Silicon (MPS) or CPU
  (CPU works but is slow — expect minutes per image, not seconds)
- A Hugging Face account + access token if the chosen model is gated
  (`CompVis/stable-diffusion-v1-4` requires accepting its license on the
  Hub once; set `HF_TOKEN` after that)

**Docker:**
- Docker Engine + Docker Compose v2
- NVIDIA Container Toolkit if you want GPU acceleration inside the
  container (see the commented `deploy.resources` block in
  `docker-compose.yml`)

---

## Installation (local dev)

### 1. Backend

```bash
cd backend
python3.11 -m venv .venv
source .venv/bin/activate

# Install the inference engine as an editable package, then the API deps
pip install -e ../prompt_to_prompt
pip install -r requirements.txt

cp ../.env.example .env
# edit .env: set HF_TOKEN if needed, DEFAULT_MODEL_ID, etc.

uvicorn app.main:app --reload --port 8000
```

Visit `http://localhost:8000/docs` for a live Swagger UI. On first
startup (`LOAD_MODEL_ON_STARTUP=true`), the app downloads the configured
model from the Hugging Face Hub — this is the slow part of first boot.

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Visit `http://localhost:3000`. In dev, `next.config.mjs` rewrites
`/api/backend/*` to `http://localhost:8000` by default (override with the
`BACKEND_URL` env var).

---

## Docker setup

```bash
cp .env.example .env
# edit .env as needed (HF_TOKEN, DEFAULT_MODEL_ID, ...)

docker compose up --build
```

- Frontend: `http://localhost:3000`
- Backend + docs: `http://localhost:8000/docs`

First boot downloads model weights into the `hf_cache` named volume —
subsequent restarts reuse them. The backend's healthcheck has a generous
`start_period` (120s) for exactly this reason; the frontend won't come up
until the backend reports healthy (`depends_on: condition: service_healthy`).

**GPU:** uncomment the `deploy.resources.reservations.devices` block for
the `backend` service in `docker-compose.yml` on a host with the NVIDIA
Container Toolkit installed. Without it, the container runs on CPU
(functional, slow). Apple Silicon (MPS) acceleration only applies when
running the backend natively (`uvicorn app.main:app`) — Docker for Mac
containers cannot access the Metal GPU.

**Scaling note:** don't scale the backend past one Uvicorn worker per GPU
— each worker loads its own full copy of the model into VRAM. Scale
horizontally (multiple `backend` replicas, each pinned to a different
GPU/host) behind a load balancer instead of increasing `--workers`.

---

## API documentation

Full interactive docs (request/response schemas, try-it-out) are always
available at `/docs` (Swagger) and `/redoc` once the backend is running.
Summary:

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness + whether the model is loaded, on which device |
| `POST` | `/generate` | Plain text-to-image generation (baseline, no editing) |
| `POST` | `/edit` | Prompt-to-Prompt edit: `[prompt, edited_prompt]` → `replace`\|`refine`\|`reweight` |
| `POST` | `/upload` | Upload a reference image (multipart) |
| `GET` | `/history?limit=&offset=` | Paginated generation/edit history |
| `DELETE` | `/history/{id}` | Delete a history record and its image files |

**Example — the "red car → blue car" edit:**

```bash
curl -X POST http://localhost:8000/edit \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "a red sports car",
    "edited_prompt": "a blue sports car",
    "edit_type": "replace",
    "cross_replace_steps": 0.8,
    "self_replace_steps": 0.4,
    "num_inference_steps": 50,
    "seed": 8888
  }'
```

Response includes both the reconstructed original and the edited image
(`image`, `original_image`), plus a `latent_id` you can pass as
`source_latent_id` on a follow-up `/edit` call to keep editing the same
underlying image.

---

## Screenshots

This README ships without screenshots because generating them would
require a running GPU-backed instance of the app with real model
weights, which isn't available in the environment this project was
built in. To generate your own:

```bash
docker compose up --build
# then, once both services are healthy:
```
1. Open `http://localhost:3000`, generate an image on **Generate**.
2. Open **Edit**, run a `replace`/`refine`/`reweight` edit.
3. Screenshot the compare slider result and drop it into a `docs/screenshots/`
   folder — happy to help wire them into this README once you have them.

---

## Deployment guide

1. **Build and push images:**
   ```bash
   docker build -t your-registry/p2p-backend -f backend/Dockerfile .
   docker build -t your-registry/p2p-frontend -f frontend/Dockerfile ./frontend
   docker push your-registry/p2p-backend
   docker push your-registry/p2p-frontend
   ```
2. **Provision a GPU host** (e.g. a cloud VM with an NVIDIA GPU + the
   NVIDIA Container Toolkit, or a managed GPU container service).
3. **Persist two volumes:** the SQLite DB + generated images
   (`backend_storage`), and the Hugging Face cache (`hf_cache`) so
   weights survive redeploys. To migrate off SQLite, point `DATABASE_URL`
   at a Postgres DSN — the ORM layer (`app/models/`) has no SQLite-specific
   SQL, so no code changes are required.
4. **Set `CORS_ORIGINS`** to your real frontend origin(s).
5. **Put a reverse proxy / TLS terminator** (nginx, Caddy, or your cloud
   provider's load balancer) in front of both services; only expose 443.
6. **Set `LOAD_MODEL_ON_STARTUP=true`** in production so the first request
   isn't the one that pays for model loading, and size your health-check
   `start_period` for the model download + load time on a cold volume.

---

## Future improvements

- **Distributed latent cache.** `editor_service`'s `latent_id` cache is
  in-memory and process-local; swap for Redis to support multiple backend
  replicas or worker restarts without losing in-flight edit sessions.
- **Background job queue.** `/generate` and `/edit` currently block the
  request for the full duration of inference. For multi-second/minute
  generations, move inference to a task queue (Celery/RQ/Arq) with a
  polling or WebSocket status endpoint, so the HTTP request returns
  immediately with a job id.
- **Attention map visualization endpoint.** `AttentionStore` already
  captures per-layer, per-step attention; a `/attention/{id}` endpoint
  exposing `ptp.utils.view_images`-rendered heatmaps would complete the
  "Attention Visualization" feature end-to-end in the UI.
- **User accounts / multi-tenant history.** The current `history` table
  is global; adding a `user_id` column and auth (e.g. OAuth via NextAuth)
  would let this run as a real multi-user product.
- **Image-conditioned editing (Null-Text Inversion).** The original repo
  also ships `null_text_w_ptp.ipynb` for editing *real* uploaded photos
  (not just generated ones) via null-text inversion — `/upload` already
  exists as the entry point; wiring inversion into `editor.py` is the
  natural next algorithmic addition.
- **Rate limiting & quotas**, given inference is the expensive resource.
- **Automated screenshot/E2E tests** (Playwright) once a GPU CI runner is
  available.

---

## License & attribution

- Original algorithm: [google/prompt-to-prompt](https://github.com/google/prompt-to-prompt),
  Copyright 2022 Google LLC, Apache License 2.0. See `prompt-to-prompt/LICENSE`
  and `prompt_to_prompt/ATTRIBUTION.md` for exactly what was ported vs.
  rewritten for compatibility.
- Paper: Hertz, A., Mokady, R., Tenenbaum, J., Aberman, K., Pritch, Y.,
  & Cohen-Or, D. (2022). *Prompt-to-Prompt Image Editing with Cross
  Attention Control.*
- Everything under `backend/`, `frontend/`, and `docker-compose.yml` is
  new application code built for this project.
