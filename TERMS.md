# Asset terms and provenance

The software supplement contains study code, prompts, settings, and an invented smoke-test example. A general redistribution license for the study-authored files is unspecified.

| Asset | Source and terms |
| --- | --- |
| Case-report JATS XML | The study selects the noncommercial portion of the PMC Open Access Subset. Check the license and attribution for each article. The acquisition pipeline records version and license provenance. [PMC Open Access Subset](https://pmc.ncbi.nlm.nih.gov/tools/openftlist/) |
| Clinical terminology | The index builder consumes licensed SNOMED CT descriptions and the human-readable SNOMED CT to ICD-10-CM map, with ICD-10-CM 2026 descriptions. Obtain those data under the applicable terms. [NLM SNOMED CT](https://www.nlm.nih.gov/healthit/snomedct/index.html) · [CMS ICD-10 files](https://www.cms.gov/medicare/coding-billing/ICD-10-codes) |
| SDBench rubric | The diagnosis and conclusion pair prompts identify the upstream SDBench commit in their headers. Its MIT license is included. [Upstream license](https://github.com/microsoft/sdbench/blob/304ce9625a046cea97d64e3b1ba5d19217b5095c/LICENSE) · [License copy](judges/SDBENCH_LICENSE.txt) |
| Model weights and hosted models | Recorded provider IDs, checkpoint revisions, and generation settings are in the [forecast configuration](zero_shot/configs/settings.json) and stage configs. Provider and checkpoint terms govern access. |

The study artifacts support research on clinical language processing. Use the paper’s Ethical Considerations section for the discussion of identifiable details in published reports, derived notes, and conditions for redistributing case-level artifacts.
