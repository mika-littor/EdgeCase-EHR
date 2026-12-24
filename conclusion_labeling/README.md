# Reference insights from case reports

The benchmark’s reference insights use the [clinical-course prompt](prompts/clinical_course.txt) and its [structured output schema](prompts/clinical_course.json). The 100-report extraction study uses the [explicit clinical statements prompt](prompts/conclusion_hypothesis_labeling.txt), which returns a top-level array. Both use GPT-6.2 Sol, medium reasoning, and an 8,192-token cap.

Supply normalized `*.article.json` files from a frozen study input or use `normalize` to build them from full JATS XML. Use complete article text with headings and discussion. The cleaned case-report excerpts used for EHR construction lack some of that material.

```text
python conclusion_labeling/run.py normalize --xml-manifest runs/filtration/data/cohort_provenance.jsonl --xml-root runs/filtration --cohort benchmark_roster.csv --output-dir runs/articles
python conclusion_labeling/run.py prepare --articles runs/articles --mode clinical-course --run-dir runs/report-conclusions
python conclusion_labeling/run.py watch --run-dir runs/report-conclusions
```

These commands run from the supplement root. Normalization needs `pmcid`, `xml_path`, publication bounds, and optionally `xml_sha256` in the acquisition manifest. It can read the article title directly from JATS. `--cohort` takes a CSV or JSONL of selected PMCIDs and reconciles them against that manifest. Normalize each acquisition window with its own XML root and the roster subset for that window. The output directory can collect both runs. Preparation writes requests locally. Batch commands use `OPENAI_API_KEY` and preserve raw receipts and responses. `submit` and `collect` run a single pass.

For the 100-report prompt use `--mode novelty` with the applicable article files. The reconstructed runner uses Batch for both modes, including the pilot originally run via direct Responses. A fresh full-cohort run generates all supplied references. The published run reused 100 earlier extractions. For exact replay use the original normalized bytes and saved output snapshot.

`results/findings.jsonl` contains the reference insights, supporting evidence and a list of statements for each report. Supply the completed file to the [insight judge](../judges/README.md). Quote checks flag nonmatching spans in the normalized article blocks. Human support, qualification, and completeness judgments remain study annotations.
