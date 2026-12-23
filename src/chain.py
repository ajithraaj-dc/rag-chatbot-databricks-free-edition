"""RAG chain for the appliance-troubleshooting chatbot.

Self-contained LangChain chain (models-from-code): this file is the deployable artifact logged
to Unity Catalog with mlflow.langchain.log_model(lc_model=<path to this file>).

Endpoint and index names are read from environment variables with defaults, so the same
file works in any workspace. On Model Serving, DATABRICKS_HOST / DATABRICKS_TOKEN are
auto-injected from the model's declared MLflow resources — do NOT set them manually.
"""
import os

import mlflow
from databricks.vector_search.client import VectorSearchClient
from databricks_langchain import ChatDatabricks, DatabricksVectorSearch
from langchain_classic.chains import RetrievalQA
from langchain_classic.prompts import PromptTemplate

VECTOR_SEARCH_ENDPOINT_NAME = os.environ.get("VECTOR_SEARCH_ENDPOINT_NAME", "doc-vector-endpoint")
INDEX_NAME = os.environ.get("VECTOR_SEARCH_INDEX_NAME", "llm.rag.docs_idx")
LLM_ENDPOINT_NAME = os.environ.get("LLM_ENDPOINT_NAME", "databricks-meta-llama-3-3-70b-instruct")


def get_retriever(persist_dir: str = None):
    vsc = VectorSearchClient(
        workspace_url=os.environ.get("DATABRICKS_HOST"),
        personal_access_token=os.environ.get("DATABRICKS_TOKEN"),
    )
    vs_index = vsc.get_index(
        endpoint_name=VECTOR_SEARCH_ENDPOINT_NAME, index_name=INDEX_NAME
    )

    # Databricks-managed embeddings: do NOT pass embedding / text_column
    vectorstore = DatabricksVectorSearch(index_name=vs_index.name)

    return vectorstore.as_retriever()


chat_model = ChatDatabricks(
    endpoint=LLM_ENDPOINT_NAME, max_tokens=200
)

TEMPLATE = """You are an assistant for home appliance user. You are answering how to. maintanence and troubleshooting questions regarding the apppliances you have data on. If the question is not related to one of these topics kindly decline to answer politely. If you don't know the answer, just say that you don't know, don't try to make up an answer. If the question appears to be for appliance you don't have data on, say so. Keep the answer as concise as possible. Provide all answers only in English.
Use the following pieces of context to answer the question at the end:
{context}
Question: {question}
Answer:
"""

prompt = PromptTemplate(template=TEMPLATE, input_variables=["context", "question"])

chain = RetrievalQA.from_chain_type(
    llm=chat_model,
    chain_type="stuff",
    retriever=get_retriever(),
    chain_type_kwargs={"prompt": prompt},
)

mlflow.models.set_model(chain)
