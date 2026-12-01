"""Postgres for chat history (checkpointer) and long-term memories (store).

Works with any Postgres that has the pgvector extension: local, Neon or
Supabase (both have free tiers). Free serverless databases close idle
connections, so the pool checks a connection before lending it out and
recycles idle ones.
"""

from langchain_openai import OpenAIEmbeddings
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.store.postgres import PostgresStore
from psycopg_pool import ConnectionPool

from settings import Settings

EMBEDDING_DIMS = 1536


def connect_db(settings: Settings) -> tuple[PostgresStore, PostgresSaver]:
    if settings.db_uri is None:
        raise RuntimeError("DB_URI is not set")
    try:
        pool = ConnectionPool(
            settings.db_uri.get_secret_value(),
            min_size=1,
            max_size=5,                                  # free tiers allow few connections
            max_idle=300,                                # drop idle connections before the server does
            check=ConnectionPool.check_connection,       # survive a database that went to sleep
            kwargs={"autocommit": True, "prepare_threshold": 0},
            open=True,
        )
        store = PostgresStore(pool, index={
            "embed": OpenAIEmbeddings(model=settings.embeddings_model, dimensions=EMBEDDING_DIMS),
            "dims": EMBEDDING_DIMS,
        })
        store.setup()               # idempotent: creates tables and the vector index once
        checkpointer = PostgresSaver(pool)
        checkpointer.setup()
        return store, checkpointer
    except Exception as error:
        raise ConnectionError("could not connect to Postgres; check DB_URI") from error
