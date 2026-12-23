# RAG Chatbot on Databricks — Declarative Automation Bundle (DABS)

An end-to-end **Retrieval-Augmented Generation (RAG) chatbot** deployed entirely with a Declarative Automation Bundle (DAB). Drop appliance manuals (or any PDFs) into a Unity Catalog Volume, and the pipeline extracts and chunks the text, syncs it into a Databricks Vector Search index, and serves a LangChain RAG chain behind a Model Serving endpoint — all reproducible with one `databricks bundle deploy`.

No secrets are stored in this repo. You authenticate with your own Databricks token; everything else (catalog, schema, volume) is passed as bundle variables.

## Architecture

```
PDFs (UC Volume)  ──file-arrival job──▶  pdfplumber extraction + 1000-char chunking
        │                                        │
        │                              docs_text (Delta, CDF enabled)
        │                              docs_track (processed-file log)
        │                                        │
        │                          Vector Search index (Databricks-managed embeddings)
        │                                        ▲            ▲
        │                          nightly sync job (index refresh)
        │                                        │
        └── chain.py (LangChain RetrievalQA + ChatDatabricks) ── logged to UC model
                                                 │
                              Model Serving endpoint (scale-to-zero) ──▶ your questions
```

## What gets deployed

| Resource | Purpose |
| --- | --- |
| `rag-chatbot-setup` job | One-time setup: creates tables, ingests existing PDFs, creates the vector search index, logs the RAG chain as a UC model, creates the serving endpoint |
| `doc-to-text-chunks` job | Incrementally ingests any new PDF dropped into the volume (file-arrival trigger) |
| `doc-index-sync` job | Nightly refresh of the vector search index from `docs_text` |
| `doc-vector-endpoint` | Vector search endpoint (STANDARD) |

## Prerequisites

* A Databricks workspace (with Unity Catalog and serverless compute)
* Databricks CLI v0.298.0+ installed (`pip install databricks-cli` or see [docs](https://docs.databricks.com/aws/en/dev-tools/cli/))
* A Unity Catalog **catalog and schema you can create tables and volumes in**
* A **UC Volume** that already exists, where you will drop PDFs
* Model serving available on your workspace (Pay-As-You-Go or equivalent), for the embedding, LLM, and serving endpoints

## Authentication (your own token)

Never commit tokens. Configure the CLI once with your personal access token:

```bash
databricks auth login --host https://your-workspace-url
```

or set environment variables for a single session:

```bash
export DATABRICKS_HOST=https://your-workspace-url
export DATABRICKS_TOKEN=<your-personal-access-token>   # adb-token, kept out of the repo
```

Generate a token at *User Settings → Developer → Access tokens*.

## Deploy

Deploy everything with your own catalog, schema, and volume path:

```bash
databricks bundle deploy -t dev \
  --var catalog=<catalog> \
  --var schema=<schema> \
  --var volume_path=/Volumes/<catalog>/<schema>/<volume>
```

Optional overrides (with defaults):

| Variable | Default |
| --- | --- |
| `embedding_endpoint` | `databricks-qwen3-embedding-0-6b` |
| `llm_endpoint` | `databricks-meta-llama-3-3-70b-instruct` |
| `vector_search_endpoint_name` | `doc-vector-endpoint` |
| `model_name` | `llm.rag.my_demo_chatbot` |
| `serving_endpoint_name` | `MY_OWN_CHATBOT` |

> Note: `model_name` must be `<catalog>.<schema>.<model>`; if you override `catalog`/`schema`, pass a matching `model_name`.

## Run order

1. `databricks bundle deploy -t dev --var catalog=... schema=... volume_path=...` — deploys the jobs and the vector search endpoint.
2. Drop your PDFs into the volume (bring your own documents; demo appliance manuals are intentionally not included):

   ```bash
   databricks fs cp my_manual.pdf /Volumes/<catalog>/<schema>/<volume>/
   ```

3. Run the **rag-chatbot-setup** job once (UI → Jobs, or `databricks bundle run rag-chatbot-setup -t dev ...`). It creates `docs_text`/`docs_track`, ingests the PDFs, creates the vector index, logs the RAG model to UC, and brings up the serving endpoint. Wait for it to complete (index creation + first sync can take several minutes).
4. From then on, any new PDF dropped into the volume is picked up automatically by the **doc-to-text-chunks** job (file-arrival trigger), and the index refreshes every night via **doc-index-sync**.

## Ask the chatbot

Once the serving endpoint is `READY`:

```bash
curl https://your-workspace-url/serving-endpoints/MY_OWN_CHATBOT/invocations \
  -H "Authorization: Bearer $DATABRICKS_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "What does a SUDS message mean?"}]}'
```

## Repo layout

```
├── databricks.yml          # bundle config: variables + dev/prod targets
├── resources/              # resource definitions (jobs, vector search endpoint)
├── src/
│   ├── notebooks/          # setup + ingestion notebooks (parameterized copies)
│   ├── chain.py            # the RAG chain (self-contained, models-from-code)
│   ├── sync_index.py       # triggers a vector search index sync
│   └── create_endpoint.py  # creates the serving endpoint after the model exists
├── README.md
├── LICENSE.md
└── .gitignore
```

## Cleanup

```bash
databricks bundle destroy -t dev --var catalog=... schema=... volume_path=...
```

Then drop the UC model, tables, and index manually if desired (the setup job's artifacts).

## License

MIT — see [LICENSE.md](LICENSE.md).
