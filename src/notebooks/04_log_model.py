# Databricks notebook source
# DBTITLE 1,pip installs
# MAGIC %pip install -U databricks-vectorsearch langchain langchain-community langchain-classic databricks-langchain
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,REGISTER THE CHAIN AS MODEL IN UC
# 04 — Log the RAG chain as a UC model (models-from-code)
#
# The deployable artifact is chain.py in the bundle's src/ directory; its path is
# passed by the setup job (chain_path parameter).
dbutils.widgets.text("model_name", "llm.rag.my_demo_chatbot")
dbutils.widgets.text("index_name", "llm.rag.docs_idx")
dbutils.widgets.text("llm_endpoint", "databricks-meta-llama-3-3-70b-instruct")
dbutils.widgets.text("chain_path", "")

model_name = dbutils.widgets.get("model_name")
index_name = dbutils.widgets.get("index_name")
llm_endpoint = dbutils.widgets.get("llm_endpoint")
chain_path = dbutils.widgets.get("chain_path")

from mlflow.models import infer_signature
import mlflow
from mlflow.models.resources import DatabricksServingEndpoint, DatabricksVectorSearchIndex

mlflow.set_registry_uri("databricks-uc")

question = {"query": "What does a SUDS message mean?"}
answer = {"query": "What does a SUDS message mean?", "result": "Sample answer."}

with mlflow.start_run(run_name="appliance_chatbot_run") as run:
    signature = infer_signature(question, answer)
    model_info = mlflow.langchain.log_model(
        lc_model=chain_path,                      # path to chain.py, not the chain object
        name="chain",                             # replaces artifact_path
        registered_model_name=model_name,
        resources=[                               # replaces loader_fn=get_retriever; auto-injects
            DatabricksServingEndpoint(endpoint_name=llm_endpoint),  # DATABRICKS_HOST/TOKEN at serving
            DatabricksVectorSearchIndex(index_name=index_name),
        ],
        pip_requirements=[
            "mlflow==" + mlflow.__version__,
            "langchain-core",
            "databricks-langchain",
            "databricks-vectorsearch",
        ],
        input_example=question,
        signature=signature,
    )

print(model_info.model_uri)

# COMMAND ----------

