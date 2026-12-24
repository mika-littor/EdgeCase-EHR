# PMC case-report download and filtration

The two presets and the final window below cover the paper's collection period, June 1 through November 30, 2026. They keep the model and batch settings of the completed acquisition runs. Use a separate output directory for each cohort.

| Preset | Inclusive publication window |
| --- | --- |
| `parent` | 2026-06-01 to 2026-10-23 |
| `extension` | 2026-10-24 to 2026-11-22 |

PMC ESearch uses the CC BY-NC, CC BY-NC-SA and CC BY-NC-ND metadata filters to find candidate reports and excludes embargoed records. These filters describe how candidates were selected. Each article has its own [copyright and license notices](../TERMS.md). The downloader retrieves published JATS XML from the PMC AWS service. It selects XML with `article-type="case-report"` and requires the earliest electronic or print publication interval to fall wholly inside the selected window. The frozen extractor includes abstract and body text, tables, and figure captions. Live PMC results can differ from the published snapshots as records and article versions change. [NCBI ESearch documentation](https://www.ncbi.nlm.nih.gov/sites/books/NBK25499/) · [PMC AWS service](https://pmc.ncbi.nlm.nih.gov/tools/pmcaws/)

The final collection wave reuses `extension` with explicit bounds `--start-date 2026-11-23 --end-date 2026-11-30`. All three windows use the same [V4 prompt](prompts/filter_v4_2026-10-07_gpt54_optimized_checklist.txt). Its SHA-256 is `fe33ab31bf45cd83fe4c347f9cd28467d95095440c82e166c00eacf2866feaa8`. The request sends the prompt as a developer message and the extracted manuscript as a user message. The recorded model was `gpt-5.4` with reasoning effort `none` and a 4,096-token completion cap, using Chat Completions through the Batch API. After an eligible decision, the frozen cleaner removes nonclinical sections and records any cases with an empty narrative.

## Run locally

Use a Python 3.12 environment. From this directory, run the following commands.

```text
python -m pip install -r requirements.txt
python run.py download --cohort parent --run-dir runs/parent
python run.py prepare --run-dir runs/parent
```

`download` writes XML, version metadata, the decision ledger, and `data/cohort_all.jsonl` under the run directory. Repeat the command to resume. To reuse original pilot XML and metadata where available, add `--pilot-cache <pilot-run-dir>` when initializing the run. The cache directory must contain `data/` and is read-only from the pipeline's perspective.

For an incremental update, select the extension settings and provide both inclusive publication bounds with `--start-date YYYY-MM-DD --end-date YYYY-MM-DD`. Use a new run directory. Once initialized, the directory keeps those bounds across all stages and resumes.

`prepare` generates offline request JSONL under `request_preview/`. Use it to inspect the exact request bodies before submission. It requires a completed download and works without API credentials.

When ready to submit, set `OPENAI_API_KEY` in your environment or pass `--key-file` with a path outside the source project.

```text
python run.py filter --run-dir runs/parent
```

`filter` starts or resumes paid Batch requests from the same extraction, even while the separate download command is running. Use `--once` to submit or collect one pass and exit. The coordinator keeps request and response records under `streaming_batches/`. The audited reports and cleaned case reports are written to `paper/` and `dataset/`, respectively. Use `--cohort extension --run-dir runs/extension` on the initial download to run the November window.

If a download stops on stale PMC metadata or a checksum mismatch, run `check-downloads` with the same `--run-dir` to diagnose it. The preserved October recovery commands are `refresh-download-metadata` for refreshed metadata and `recover-downloads` for XML with a verified object checksum. Resume `download` afterward to reapply the eligibility checks.

## Source provenance

Use `run.py` for the paper workflow. Its XML parser and clinical narrative cleaner can also be run separately with user-supplied files:

```text
python source_snapshot/filter_metadata.py --xml-root path/to/pmc-directories --output-dir runs/candidates
python source_snapshot/combine_filtered_cases.py --cases runs/candidates/case_report_candidates.csv --batches path/to/eligibility-responses.csv --output-dir runs/cleaned
```
