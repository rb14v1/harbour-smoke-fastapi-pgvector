FastAPI + uvicorn + psycopg 3 + pgvector, no Dockerfile (Harbour generates it). Store: PostgreSQL with pgvector via `DATABASE_URL`; optional Azure OpenAI via `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENTS` (first name containing "embed"), else a fake 8-dim embedding.
`GET /healthz` returns `ok`; `GET /smoke` embeds a text, stores it, runs one nearest-neighbour query and returns `{"ok": true, "embedder": "azure_openai"|"fake", ...}`.
`CREATE EXTENSION IF NOT EXISTS vector` runs at startup and in `/smoke`; 500 if `DATABASE_URL` is unset.
