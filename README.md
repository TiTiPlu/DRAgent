# DRAgent

Code and data for **An agentic multidisciplinary framework for diabetic retinopathy treatment planning**.

DRAgent coordinates an ophthalmologist, a laser specialist, an endocrinologist
and a pharmacist to draft treatment plans for clinician review. Each consulting
specialist can participate in up to three rounds. The outpatient physician and
nurse use GPT-5.

## Workflows and prompts

The [English prompt templates](prompts/) follow the numbering in the supplementary information.
Double braces mark input variables.

| Prompts | Task | Code |
|---|---|---|
| 1–7 | Case generation, specialist consultation and nurse consolidation | [Pipeline](agents/pipeline.py) · [Dify workflows](agents/dsl/) |
| 8–10 | Direct LLM and Single+RAG | [Comparators](agents/comparators.py) |
| 11–12 | Ophthalmic NCR | [Scoring](evaluation/scoring.py) |
| 13–14 | Endocrine NCR | [Scoring](evaluation/scoring.py) |
| 15 | Clinical safety audit (NNCR) | [Scoring](evaluation/scoring.py) |
| 16 | Plan distillation for textual similarity | [Distillation](evaluation/distill.py) |

## Data

| [Dataset](DR_treatment_planning_dataset/) | Contents |
|---|---|
| `Hybrid/` | 1,040 hybrid cases with physician-revised reference plans |
| `real/` | De-identified sample from the 100-case validation cohort (50 ZOC, 50 ZQ) |
| `large_data/` | 4,392 automatically generated cases |

The [evaluation split](evaluation_split_588.csv) identifies 588 hybrid cases,
including the 187 selected for blinded evaluation. [Supplementary Data 1](Supplementary_Data_1_drafting_model_manifest.csv)
lists the DR grade and the model that drafted each reference plan. Excluding
the 147 references drafted by the backbone under evaluation leaves 441 cases.

For the hybrid and large-scale datasets, use the image identifiers to retrieve
fundus photographs from EyeQ/EyePACS, OIA-DDR, MMRDR, IDRiD or APTOS 2019
under their respective licenses.
The complete dataset will be released upon acceptance.

## Setup

Use Python 3.10 or later. Import [the workflows](agents/dsl/) into Dify.
Build the knowledge bases from the five guidelines cited in the paper and
replace `dataset_ids` with your own. Set the following environment variables:

```bash
pip install -r requirements.txt

export LLM_API_KEY=...              # backbone for the outpatient physician
export DISTILL_API_KEY=...          # plan distillation
export DIFY_OPHTHALMOLOGIST_KEY=app-...
export DIFY_LASER_SURGEON_KEY=app-...
export DIFY_ENDOCRINOLOGIST_KEY=app-...
export DIFY_PHARMACIST_KEY=app-...
export DIFY_NURSE_KEY=app-...
export DIFY_STYLE_TRANSFER_KEY=app-...
export DR_DATA_ROOT=/path/to/data
```

Use the same backbone across all four specialist apps: GPT-5, Gemini 2.5 Flash,
DeepSeek-V3.1 or Qwen3.5-flash. Keep `REPORT_MODEL=gpt-5` and the nurse on GPT-5.

For DeepSeek-V3.1, Direct LLM and DRAgent used the `deepseek-chat` endpoint.
Single+RAG and the endocrinologist ablation used `deepseek-ai/DeepSeek-V3.1`
locally in non-thinking mode.

## Generate plans

Place the grade-specific CSV files (`DR-1.csv` through `DR-4.csv`, columns
`id,type,report,date`) in `DR_DATA_ROOT`. Use a separate root for each
backbone because the pipeline caches each stage.

```bash
python agents/pipeline.py
```

To generate records from images first, enable `RUN_STEPS_1_TO_3` in
[the pipeline](agents/pipeline.py) and set `EYEGRAPH_CAPTIONS_JSON` to a JSON file
mapping image filenames to assistive reports. Set `REPORT_COHORT=hybrid` for
[Prompt 1](prompts/01.txt) with the fundus image, DR grade and EyeGraph report.
The default `large_data` mode also samples demographic and metabolic variables.

### Comparators

Use the same case and backbone for both comparators. Direct LLM uses no
retrieval. Single+RAG retrieves from the five guidelines and performs up to
nine self-reviews. HuatuoGPT-3-32B is a direct-only comparator.

```python
from agents.comparators import direct, single_rag

# complete(system, user) and retrieve(query) must each return text.
baseline = direct(case, grade, complete)
control = single_rag(case, grade, complete, retrieve)["plan"]
```

## Evaluate

### Guideline compliance and clinical safety

Set `GLM_CHAT_URL` to the full chat-completions endpoint of your local GLM-5.3
deployment. Set `GLM_MODEL` if the deployment name differs from `GLM-5.3`,
and `GLM_API_KEY` if required. Use de-identified inputs and keep outputs
private because they include clinical excerpts.

```bash
# Run once per case per specialty, before supplying any candidate plans.
python evaluation/scoring.py freeze --scheme ophthalmic --grade DR3 --case case.txt --out eye.json
python evaluation/scoring.py freeze --scheme endocrine --grade DR3 --case case.txt --out endocrine.json
# Reuse these two files across all workflows and backbones for this case.
python evaluation/scoring.py ncr --case case.txt --plan plan.txt --frozen eye.json --out plan-eye.json
python evaluation/scoring.py ncr --case case.txt --plan plan.txt --frozen endocrine.json --out plan-endo.json
python evaluation/scoring.py nncr --case case.txt --plan plan.txt --out plan-safety.json
```

**NCR** = 100 × satisfied weight / applicable weight. The [rubric](evaluation/ncr_items.json)
lists 24 ophthalmic and 14 endocrine criteria. Freeze the applicable criteria
once per case and specialty, then reuse them across workflows and backbones.

**NNCR** covers 43 items. Report the proportion of plans with any hit, mean
hits per plan, and the proportions with active decision errors or clinical
omissions. B8 contributes to both categories and counts once overall. B3
contributes only to overall hits. D7 counts as an omission. Hits are audit
findings, not adverse events.

### Textual similarity

Distill generated plans and physician reference plans into the same decision
fields before computing weighted BLEU-1 to BLEU-4, ROUGE-L, METEOR and BERTScore-F1.
The example uses the hybrid cohort weights. For real-world cases, use only
the five fields with weights in the Real column of Supplementary Table 3
when setting `WEIGHTS` in [objective_metrics.py](evaluation/objective_metrics.py).
See [input layouts](evaluation/loader.py) for file names and directory structure.

```bash
python evaluation/distill.py --layout agent --run-root run/gpt5/ --model-name gpt5
python evaluation/objective_metrics.py --layout agent --run-root run/gpt5/ \
    --model-name gpt5 --ref-root reference/ --out metrics_agent.csv
```

Run offline tests with `python -m unittest discover -s tests`.

## License

Code: MIT. Data: CC BY-NC 4.0.
