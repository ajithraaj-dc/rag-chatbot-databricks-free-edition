"""Trigger a sync of a Delta Sync vector search index.

Run by the nightly doc-index-sync job so the index picks up rows added to docs_text
by the ingestion job. Equivalent to the index's auto-created sync pipeline trigger.

Usage:
    python sync_index.py --endpoint-name <vs-endpoint> --index-name <catalog.schema.index>
"""
import argparse

from databricks.vector_search.client import VectorSearchClient

parser = argparse.ArgumentParser()
parser.add_argument("--endpoint-name", required=True, help="Vector search endpoint name")
parser.add_argument("--index-name", required=True, help="Full index name (catalog.schema.index)")
args = parser.parse_args()

vsc = VectorSearchClient(disable_notice=True)
index = vsc.get_index(endpoint_name=args.endpoint_name, index_name=args.index_name)

index.sync()

print(f"Sync triggered for index {args.index_name} on endpoint {args.endpoint_name}.")
