# Databricks notebook source
# DBTITLE 1,pip installs
# MAGIC %pip install databricks-vectorsearch
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Create vector search index and wait until ONLINE
# 03 — Create the vector search index (Delta Sync, Databricks-managed embeddings)
#
# Parameters are passed by the bundle setup job; widget defaults allow interactive runs.
dbutils.widgets.text("catalog", "llm")
dbutils.widgets.text("schema", "rag")
dbutils.widgets.text("vector_search_endpoint_name", "doc-vector-endpoint")
dbutils.widgets.text("embedding_endpoint", "databricks-qwen3-embedding-0-6b")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
vs_endpoint = dbutils.widgets.get("vector_search_endpoint_name")
embedding_endpoint = dbutils.widgets.get("embedding_endpoint")

index_name = f"{catalog}.{schema}.docs_idx"
source_table = f"{catalog}.{schema}.docs_text"
print(f"Creating index {index_name} on {source_table} (endpoint: {vs_endpoint})")

import time
from databricks.vector_search.client import VectorSearchClient

vsc = VectorSearchClient(disable_notice=True)

index_exists = False
try:
    vsc.get_index(endpoint_name=vs_endpoint, index_name=index_name)
    index_exists = True
    print("Index already exists; skipping creation.")
except Exception:
    pass

if not index_exists:
    # DELTA_SYNC index with Databricks-managed embeddings on the text column.
    # TRIGGERED sync: refreshed on demand by the nightly sync job.
    vsc.create_delta_sync_index(
        endpoint_name=vs_endpoint,
        index_name=index_name,
        source_table_name=source_table,
        pipeline_type="TRIGGERED",
        primary_key="id",
        embedding_source_column="text",
        embedding_model_endpoint_name=embedding_endpoint,
        wait_until_ready=True,
    )
    print("Index created.")

# Wait for the index to come fully ONLINE (first sync embeds every chunk)
while True:
    desc = vsc.get_index(endpoint_name=vs_endpoint, index_name=index_name).describe()
    status = desc.get("status", {})
    detailed_state = status.get("detailed_state", "")
    print(f"Index state: {detailed_state}")
    if detailed_state.startswith("ONLINE"):
        print(f"Index is ONLINE ({status.get('indexed_row_count', 0)} rows indexed).")
        break
    time.sleep(30)

# COMMAND ----------

