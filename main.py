import os
from contextlib import asynccontextmanager

import numpy as np
import psycopg
from fastapi import FastAPI
from fastapi.responses import JSONResponse, PlainTextResponse
from pgvector.psycopg import register_vector

from embed import embed


@asynccontextmanager
async def lifespan(_app):
    if os.environ.get("DATABASE_URL"):
        with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/healthz", response_class=PlainTextResponse)
def healthz():
    return "ok"


@app.get("/smoke")
def smoke():
    url = os.environ.get("DATABASE_URL")
    if not url:
        return JSONResponse({"ok": False, "error": "DATABASE_URL is not set"}, status_code=500)
    text = "harbour smoke test"
    try:
        vec, embedder = embed(text)
        table = f"smoke_docs_{embedder}"  # one table per embedder: the vector sizes differ
        with psycopg.connect(url, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            register_vector(conn)
            conn.execute(f"CREATE TABLE IF NOT EXISTS {table} (id serial PRIMARY KEY, content text, embedding vector)")
            conn.execute(f"INSERT INTO {table} (content, embedding) VALUES (%s, %s)", (text, np.array(vec)))
            row = conn.execute(f"SELECT content, embedding <=> %s FROM {table} ORDER BY 2 LIMIT 1", (np.array(vec),)).fetchone()
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)
    return {"ok": row[0] == text, "store": "pgvector", "embedder": embedder, "dims": len(vec), "nearest": row[0], "distance": float(row[1])}
