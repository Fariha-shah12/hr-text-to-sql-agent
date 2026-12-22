# HR Text-to-SQL Agent

Ask an HR question in plain English and get an answer from the database.

The project tests one question: **can a small fine-tuned model replace a large LLM for this task, and what do you lose in accuracy for the gain in speed and cost?**

- **Agent** that reads the schema, writes SQL, runs it, and repairs failed queries
- **MCP server** that gives any MCP client safe, read-only database tools
- **Semantic layer** with business metrics, synonyms and joins
- **QLoRA fine-tuning** of Qwen2.5-Coder-1.5B, then **4-bit AWQ quantization** and **vLLM** serving
- **Router** that sends easy questions to the small model and hard or failed ones to the large model
- **Evaluation** on 50 golden questions, with repeated runs, latency and cost

All data is synthetic. It contains no real people or company records.

## How it works

```mermaid
flowchart LR
    Q[Question] --> R{Router}
    R -->|easy| S[Small model on vLLM]
    R -->|hard| L[Large LLM]
    S -->|still failing| L
    S <--> M[MCP server]
    L <--> M
    M --> C[Semantic layer]
    M --> G[SQL safety check]
    G --> D[(DuckDB)]
```

## Results

Not measured yet. Run the notebook, then paste the table from `results/summary.md` here.

| Setup | Accuracy % (mean ± std) | p95 s | USD per 1K |
|---|---|---|---|
| Large LLM | | | |
| Small, untuned | | | |
| Small + QLoRA | | | |
| Small + QLoRA + 4-bit | | | |
| Router | | | |

## Quick start

No GPU is needed for this part. Requires Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m hr_agent.generate_data
pytest
```

To ask a question, connect a large model through any OpenAI-compatible endpoint. For Azure OpenAI:

```bash
export LARGE_BASE_URL="https://YOUR-RESOURCE.openai.azure.com/openai/v1/"
export LARGE_API_KEY="..."
export LARGE_MODEL="your-deployment-name"
python -m hr_agent.agent "What was the attrition rate in 2025?" --setup large
```

On Windows PowerShell, use `$env:LARGE_API_KEY="..."` instead of `export`.

## Fine-tune, quantize and serve

Open `training/colab_pipeline.ipynb` in Google Colab with a GPU. It runs every step:

| Step | Command |
|---|---|
| Build training data | `python -m training.make_dataset` |
| Fine-tune with QLoRA | `python -m training.train_qlora --public-examples 3000` |
| Merge the adapter | `python -m training.merge` |
| Quantize to 4-bit | `python -m training.quantize` |
| Serve | `vllm serve outputs/awq-4bit --served-model-name hr-sql --max-model-len 4096` |
| Evaluate | `python -m evals.run_eval --setup small --label "small + QLoRA + 4-bit"` |
| Load test | `python -m evals.load_test --setup small` |

Fill in prices in `models.yaml` to get cost figures. Until then, cost shows as `n/a`.

## Evaluation

- **Execution accuracy.** The predicted query and the reference query are both run, and their results are compared. SQL text is not compared, because one answer can be written many ways.
- **Separate splits.** The 10 dev questions are for tuning prompts and the router. The 40 test questions are for reporting.
- **No leakage.** Training examples with the same query structure as a golden query are dropped, even if the values differ. A test enforces this.
- **Repeated runs.** Each setup runs three times and reports the mean and standard deviation.
- **Release gate.** `--min-accuracy 80` makes the command fail below that score.

## Safety

SQL written by a model is treated as untrusted:

1. It is parsed, and only one `SELECT` over known tables is allowed.
2. The connection is read-only, with file and network access turned off.
3. Queries stop after 10 seconds and return at most 200 rows.

## Limitations

- The router uses keyword rules. It catches queries that fail, but not queries that run and return a wrong answer.
- Training examples come from templates plus a public dataset, so real user wording will be more varied.
- 40 test questions is a small set. One question is worth 2.5 points, so small differences may be noise.
- Cost for the self-hosted model assumes one request at a time. Batching lowers it.

## Project structure

```
src/hr_agent/     agent, router, MCP server, safe database access, data generator
semantic_layer.yaml   table descriptions, joins and metric definitions
evals/            golden questions, scoring, evaluation and load test
training/         training data, QLoRA, merge, quantization, Colab notebook
tests/            unit and end-to-end tests that need no GPU or API key
```

## Next steps

- Distill from a larger open-weight model
- Move the database and semantic layer to Snowflake semantic views
- Replace the keyword router with a small trained classifier
- Add tracing with OpenTelemetry

## Credits

Base model: Qwen2.5-Coder-1.5B-Instruct. Public training data: `gretelai/synthetic_text_to_sql` (Apache 2.0).
