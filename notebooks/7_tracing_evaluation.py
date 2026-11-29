# Databricks notebook source
# /// script
# [tool.databricks.environment]
# base_environment = "databricks_ml_v6"
# environment_version = "6"
# dependencies = [
#   "/Workspace/Users/willis.nana@gmail.com/artifacts/arxiv_curator-0.0.2-py3-none-any.whl",
# ]
# ///
# MAGIC %md
# MAGIC """Tracing and evaluation of the call agent."""
# MAGIC
# MAGIC %md
# MAGIC # 7. Trace, evaluate and explain
# MAGIC 1. **Trace**: destination = MLflow experiment, spans per step, version/session metadata.
# MAGIC 2. **Evaluate**: reviewed dataset (`data/eval_dataset.jsonl`), a code check and a domain-specific judge.
# MAGIC 3. **Explain**: the failure found with these traces is in `docs/failure_empty_answer.md`.
# MAGIC
# MAGIC Rebuild and re-upload the wheel after code changes (see notebook 6).

# COMMAND ----------

# MAGIC %pip install --force-reinstall --no-deps /Workspace/Users/willis.nana@gmail.com/artifacts/arxiv_curator-0.0.2-py3-none-any.whl

# COMMAND ----------

dbutils.library.restartPython()  # noqa: F821

# COMMAND ----------

# DBTITLE 1,Imports
import os
import sys
import uuid

sys.path.insert(0, os.path.abspath("../src"))  # installed wheel predates evaluation.py / tracing.py

import mlflow
import nest_asyncio
from databricks.sdk import WorkspaceClient
from databricks.sdk.runtime import dbutils

from arxiv_curator.agent import CallAgent
from arxiv_curator.call_search_tool import create_search_calls_tool
from arxiv_curator.config import load_config
from arxiv_curator.evaluation import evaluate_agent
from arxiv_curator.mcp import genie_tools
from arxiv_curator.memory import LakebaseMemory
from arxiv_curator.tracing import configure_tracing

# COMMAND ----------

dbutils.widgets.text("env", "dev")
dbutils.widgets.text("git_sha", "unknown")  # no git inside a job: pass `git rev-parse --short HEAD`
env = dbutils.widgets.get("env")
os.environ["GIT_SHA"] = dbutils.widgets.get("git_sha")
cfg = load_config("project_config.yml", env)
w = WorkspaceClient()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Trace destination and one traced request

# COMMAND ----------

experiment_id = configure_tracing(cfg, env)
print(f"Traces go to experiment {cfg.experiment_path} (id {experiment_id})")

nest_asyncio.apply()
tools = [*genie_tools(w, cfg.genie_space_id), create_search_calls_tool(cfg, w)]
agent = CallAgent(cfg, tools, LakebaseMemory(cfg), workspace=w)

session_id = f"demo-{uuid.uuid4().hex[:8]}"
print(agent.chat(session_id, "Quel est le principal problème du prospect ?"))

# COMMAND ----------

# Spans and metadata of that request: call_agent > memory_load, llm_call, search_calls / query_space_*, memory_save
trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
print([(s.name, str(s.span_type)) for s in trace.data.spans])
print("tags    :", {k: v for k, v in trace.info.tags.items() if k in ("agent_version", "git_sha", "environment")})
print("session :", trace.info.trace_metadata.get("mlflow.trace.session"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Evaluation: reviewed dataset + code check + judge
# MAGIC `non_empty_answer` and `uses_expected_tool` are code checks; `sales_call_answer` is a judge that compares the
# MAGIC answer with the reviewed `expected_facts`.

# COMMAND ----------

results = evaluate_agent(agent, "../data/eval_dataset.jsonl")  # the notebook runs from notebooks/
print(results.metrics)