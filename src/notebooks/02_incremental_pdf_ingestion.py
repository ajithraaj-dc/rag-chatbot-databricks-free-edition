# Databricks notebook source
# DBTITLE 1,pip installs
# MAGIC %pip install pdfplumber langchain langchain-text-splitters
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,List pdf files in Volume
# 02 — Incremental PDF ingestion
#
# Parameters are passed by the bundle jobs (catalog / schema / volume_path) and
# fall back to widgets with defaults for interactive runs.
dbutils.widgets.text("catalog", "llm")
dbutils.widgets.text("schema", "rag")
dbutils.widgets.text("volume_path", "/Volumes/llm/rag/pdf_volume")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
volume_path = dbutils.widgets.get("volume_path")

from pyspark.sql.functions import substring_index

# list all the files in the directory
file_paths = [file.path for file in dbutils.fs.ls(volume_path)]
print(file_paths)

# everything after the last / is the file name
df = spark.createDataFrame(file_paths, "string").select(
    substring_index("value", "/", -1).alias("file_name")
)
df.show()

# COMMAND ----------

# DBTITLE 1,Check for files not yet processed, extract and chunk
import os
import pdfplumber  # to read the pdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

# GET LIST OF ALREADY PROCESSED FILES BEFORE PROCESSING
processed_files = spark.sql(
    f"SELECT DISTINCT file_name FROM {catalog}.{schema}.docs_track"
).collect()
processed_files = set(row["file_name"] for row in processed_files)
print(f"Already processed: {processed_files}")

# new files are the only ones to be processed
new_files = [file for file in os.listdir(volume_path) if file not in processed_files]
print(f"New files to process: {new_files}")

all_text = ""  # stores text from all new pdf files
for file_name in new_files:
    pdf_path = os.path.join(volume_path, file_name)
    with pdfplumber.open(pdf_path) as pdf:
        for pdf_page in pdf.pages:
            single_page_text = pdf_page.extract_text()
            all_text = all_text + "\n" + single_page_text

# split the text into chunks
length_function = len
splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", " ", ""],
    chunk_size=1000,
    chunk_overlap=200,
    length_function=length_function,
)

chunks = splitter.split_text(all_text)
print(f"{len(chunks)} chunks extracted from {len(new_files)} new file(s)")

# COMMAND ----------

# DBTITLE 1,Pandas UDF to chunk text data for insert
from pyspark.sql.functions import pandas_udf
import pandas as pd


@pandas_udf("array<string>")
def get_chunks(dummy):
    return pd.Series([chunks])


# Register the UDF
spark.udf.register("get_chunks_udf", get_chunks)

# COMMAND ----------

# DBTITLE 1,Insert chunked data into docs_text table
# Insert the chunked data into docs_text (0 rows if there were no new files)
spark.sql(
    f"""
    INSERT INTO {catalog}.{schema}.docs_text(text)
    SELECT explode(get_chunks_udf('dummy')) AS text
    """
)

# COMMAND ----------

# DBTITLE 1,Update docs_track so files aren't processed again
df.createOrReplaceTempView("temp_table")

# INSERT only rows that do not exist in the tracking table
spark.sql(
    f"""
    INSERT INTO {catalog}.{schema}.docs_track
    SELECT * FROM temp_table
    WHERE NOT EXISTS(
        SELECT 1 FROM {catalog}.{schema}.docs_track
        WHERE temp_table.file_name = {catalog}.{schema}.docs_track.file_name
    )
    """
)

# CHUNKS STORED IN docs_text
# PROCESSED FILE NAMES STORED IN docs_track
print("Incremental ingestion complete.")

# COMMAND ----------

