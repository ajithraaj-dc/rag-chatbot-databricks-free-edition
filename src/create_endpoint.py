"""Create the Model Serving endpoint for the logged UC RAG model.

Run by the setup job AFTER the model has been logged to UC (task 04). Matches the
showcase endpoint config: CPU workload, scale-to-zero enabled, max 4 concurrency,
no batching.

IMPORTANT: only non-Databricks environment variables are set here (chain parameters).
DATABRICKS_HOST / DATABRICKS_TOKEN must NOT be set on the served entity — they are
auto-injected from the model's declared MLflow resources.

Usage:
    python create_endpoint.py --model-name <catalog.schema.model> --serving-endpoint-name <name> \
        --vector-search-endpoint-name <vs-endpoint> --index-name <catalog.schema.index> --llm-endpoint <endpoint>
"""
import argparse
import time

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.serving import ServedEntitySpecInput
from mlflow import MlflowClient

parser = argparse.ArgumentParser()
parser.add_argument("--model-name", required=True, help="UC model name (catalog.schema.model)")
parser.add_argument("--serving-endpoint-name", required=True)
parser.add_argument("--vector-search-endpoint-name", required=True)
parser.add_argument("--index-name", required=True)
parser.add_argument("--llm-endpoint", required=True)
args = parser.parse_args()

# Resolve the latest version of the logged model
mlflow.set_registry_uri("databricks-uc")
client = MlflowClient(registry_uri="databricks-uc")
versions = client.search_model_versions(f"name='{args.model_name}'")
if not versions:
    raise RuntimeError(
        f"No versions found for model {args.model_name}. Run the model-logging task first."
    )
latest = max(versions, key=lambda v: int(v.version))
print(f"Serving {args.model_name} version {latest.version}")

w = WorkspaceClient()

spec = ServedEntitySpecInput(
    entity_name=args.model_name,
    entity_version=latest.version,
    workload_size="Small",
    workload_type="CPU",
    scale_to_zero_enabled=True,
    min_provisioned_concurrency=0,
    max_provisioned_concurrency=4,
    environment_variables={
        # Chain parameters (NOT credentials): picked up by chain.py at inference time
        "VECTOR_SEARCH_ENDPOINT_NAME": args.vector_search_endpoint_name,
        "VECTOR_SEARCH_INDEX_NAME": args.index_name,
        "LLM_ENDPOINT_NAME": args.llm_endpoint,
    },
)

try:
    w.serving_endpoints.get(name=args.serving_endpoint_name)
    print(f"Serving endpoint {args.serving_endpoint_name} already exists; leaving it unchanged.")
except Exception:
    w.serving_endpoints.create(
        name=args.serving_endpoint_name, served_entities=[spec]
    )
    print(f"Created serving endpoint {args.serving_endpoint_name}.")

# Wait for the endpoint to become READY (index/model deployment can take a while)
for _ in range(60):
    endpoint = w.serving_endpoints.get(name=args.serving_endpoint_name)
    if endpoint.state.ready:
        print(f"Endpoint {args.serving_endpoint_name} is READY.")
        break
    time.sleep(20)
else:
    raise RuntimeError(
        f"Timed out waiting for endpoint {args.serving_endpoint_name} to become READY."
    )
