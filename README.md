# DRAgent

Code and data for **"An agentic multidisciplinary framework for diabetic
retinopathy treatment planning"**.

DRAgent is a role-based multi-agent system in which an ophthalmologist, a laser
surgeon, an endocrinologist and a pharmacist deliberate to produce an
individualized, guideline-grounded treatment plan from a fundus image and a
clinical record.

## Revised study

The four specialist backbones are GPT-5, Gemini 2.5 Flash, DeepSeek-V3.1 and
Qwen3.5-flash. The outpatient physician and both nurse consolidation steps
remain on GPT-5. Direct LLM uses the same case without guideline retrieval.
Single+RAG uses one backbone, the same five guidelines and up to nine
self-reviews. DRAgent allows three rounds per consulting specialist.
HuatuoGPT-3-32B is an additional **direct-only** comparator.

| Supplementary prompts | Contents | Implementation |
|---|---|---|
| 1–7 | Case generation, ophthalmology, laser, endocrinology, first consolidation, pharmacy, second consolidation | [Pipeline](agents/pipeline.py) and [Dify apps](agents/dsl/) |
| 8–10 | Direct LLM and Single+RAG | [Comparators](agents/comparators.py) |
| 11–12 | Ophthalmic NCR: case selection and scoring | [GLM reference implementation](evaluation/revision.py) |
| 13–14 | Endocrine NCR: case selection and scoring | [GLM reference implementation](evaluation/revision.py) |
| 15 | Grouped 43-item NNCR safety audit | [GLM reference implementation](evaluation/revision.py) |
| 16 | Treatment plan distillation | [Distillation](evaluation/distill.py) |

[Prompts 01–16](prompts/) are the English templates from the revised
supplement, with double braces for variables. The Python adapters add
input handling and output validation; they are not exports of the historical
serving environment. This repository is for research, not clinical deployment.

## Structure

```
agents/
  dsl/            Dify workflow for each clinical agent
  pipeline.py     Full pipeline: fundus image -> clinical record -> treatment plan
evaluation/
  revision.py          Fixed-denominator NCR and grouped NNCR (GLM-5.3)
  ncr_items.json       Item criteria, applicability and weights (Supplementary Tables 1–2)
  dsl/                 Legacy scoring workflows only
  loader.py            Locates plans and references for either output layout
  ncr_scoring.py       Legacy Claude scoring only
  distill.py           Structured distillation of plans before similarity
  objective_metrics.py Weighted BLEU / ROUGE-L / METEOR / BERTScore (Suppl. Table 3)
DR_treatment_planning_dataset/
  Hybrid/              Hybrid real-synthetic cases (physician-revised)
  real/                De-identified real clinical cases (sample)
  large_data/          Released sample of 4,392 DRAgent-generated cases
```

## Agents

| Agent | Implementation |
|---|---|
| Outpatient physician | `ReportGenerator` in `agents/pipeline.py` |
| Ophthalmologist | `agents/dsl/ophthalmologist.yml` |
| Laser surgeon | `agents/dsl/laser_surgeon.yml` |
| Endocrinologist | `agents/dsl/endocrinologist.yml` |
| Pharmacist | `agents/dsl/pharmacist.yml` |
| Nurse | `agents/dsl/nurse.yml` |

`agents/dsl/style_transfer.yml` is not an agent; it applies the DR terminology
library during clinical-record construction.

Each specialist DSL follows the same structure: summarise the input, retrieve
from the role-specific guideline knowledge base, refine the retrieved text, then
reason within the role. Import each `.yml` into Dify and set the resulting app
key as an environment variable below.

## Setup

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

Keep `REPORT_MODEL=gpt-5` and the nurse DSL unchanged. Configure the same
study backbone in the four specialist apps, including their retrieval and
reasoning nodes. Use separate output roots for different runs to avoid reusing
another model's cache. For image-based case construction, set
`EYEGRAPH_CAPTIONS_JSON` to a mapping from image filenames to assistive reports.
For treatment planning, reuse the same structured record across workflows.

The study used DeepSeek-V3.1 via the then-current `deepseek-chat` endpoint for
Direct LLM and DRAgent; Single+RAG and the endocrinologist ablation used
`deepseek-ai/DeepSeek-V3.1` locally in non-thinking mode. A floating API alias
does not guarantee the same model version.

## Run

```bash
python agents/pipeline.py
```

Toggle `RUN_STEPS_1_TO_3` (image → clinical record) and `RUN_STEPS_4_TO_5`
(consultation → final plan) at the top of the file. Each stage is cached per
case, so an interrupted run resumes where it stopped.

### Comparators

```python
from agents.comparators import direct, single_rag

# Supply complete(system, user) -> str and retrieve(query) -> str.
# Use one fixed backbone per comparison; retrieve from the five guidelines.
baseline = direct(case, grade, complete)
control = single_rag(case, grade, complete, retrieve)
plan = control["plan"]
```

## Evaluate

### Fixed-denominator NCR and clinical safety

Use a trusted local GLM-5.3 deployment with a chat-completions interface.
Set `GLM_CHAT_URL` to its full endpoint, `GLM_MODEL` to its deployment name
(default `GLM-5.3`) and optionally `GLM_API_KEY`. No scoring endpoint is set by
default. Use only authorized, de-identified inputs. Keep local outputs private:
they can contain verbatim evidence from the record and plan.

```bash
# Run once per case per specialty, before supplying any candidate plans.
python evaluation/revision.py freeze --scheme ophthalmic --grade DR3 --case case.txt --out eye.json
python evaluation/revision.py freeze --scheme endocrine --grade DR3 --case case.txt --out endocrine.json
# Reuse these two files across all workflows and backbones for this case.
python evaluation/revision.py ncr --case case.txt --plan plan.txt --frozen eye.json --out plan-eye.json
python evaluation/revision.py ncr --case case.txt --plan plan.txt --frozen endocrine.json --out plan-endo.json
python evaluation/revision.py nncr --case case.txt --plan plan.txt --out plan-safety.json
```

- NCR is 100 × satisfied weight / applicable weight. There are 24 ophthalmic
  criteria (C3 and C4 are not used) and 14 endocrine criteria (A1, A2, U1, U2
  and case-triggered X1–X10). P8 is PRP-specific. The cataract flag has no
  independent weight. See [the rubric](evaluation/ncr_items.json).
- NNCR uses six calls (A, B, C, D, E and F+D7). Report the fraction of plans
  with any hit, mean hits per plan, and the fractions with any active decision
  error or clinical omission. B8 belongs to both dimensions but counts once
  overall. B3 counts only toward overall hits. D7 is an omission, not a
  decision error. Hits are audit findings, not adverse events.
- The executable templates and response schemas are assembled in
  [revision.py](evaluation/revision.py) by `ask_prompt`, `endocrine` and
  `group_schema`. Missing, duplicate or inconsistent verdicts fail validation.
  Outputs are never overwritten. Run `python -m unittest discover -s tests`
  for offline checks with synthetic responses.
- The earlier Claude workflows in `evaluation/dsl/` and `ncr_scoring.py`
  are retained for historical comparisons, **not** the revised GLM analysis.

### Textual similarity

The unified evaluator has two explicit layouts:

- `--layout agent`: `--run-root` is one `agents/pipeline.py` output root and
  contains `DR-1` through `DR-4` directly. Reports normally sit beside plans.
  For a consolidated plan-only copy, pass the grade-stratified report tree with
  `--report-root` explicitly.
- `--layout llm`: `--run-root` contains `{model}/{DR-N}/{case_id}.md`, the flat
  output produced by the standalone-LLM generators (and used by HuatuoGPT-3).
  `--report-root` is required.

Objective similarity (distil first, then score):

```bash
export DISTILL_API_KEY=...

python evaluation/distill.py --layout agent --run-root run/gpt5/ --model-name gpt5
python evaluation/objective_metrics.py --layout agent --run-root run/gpt5/ \
    --model-name gpt5 --ref-root reference/ --out metrics_agent.csv
```

For an agent run, each clinical report is read from the pipeline case directory:
`{run-root}/{DR-N}/{case_id}/眼底病病例报告.md`. Physician-reference
abstracts use `reference/{DR-N}/{case_id}/治疗方案_abstract.md`.

Standalone-LLM plans use `{run-root}/{model}/{DR-N}/{case_id}.md`; their
distilled form is `{case_id}_abstract.md` in the same directory. Their reports
are read from `{report-root}/{DR-N}/{case_id}/眼底病病例报告.md`.

## Data

`DR_treatment_planning_dataset/` contains three subsets, each a directory of
cases holding a clinical record and the corresponding treatment plan:

| Subset | Role in the study |
|---|---|
| `Hybrid/` | Physician-revised cases; the primary evaluation benchmark |
| `real/` | Multi-center real clinical cases; independent validation |
| `large_data/` | Released sample of 4,392 DRAgent-generated cases |

The released hybrid subset contains 1,040 cases: 338 DR-1, 396 DR-2,
222 DR-3, and 84 DR-4. Each case includes both a clinical record and a
physician-revised treatment plan.

`evaluation_split_588.csv` identifies the 588 hybrid cases used for the
comparative and ablation experiments. Its columns record the case identifier
(`case_id`), the corresponding source fundus-image identifier
(`source_image_id`), and the DR severity grade (`dr_grade`).

[Supplementary Data 1](Supplementary_Data_1_drafting_model_manifest.csv)
links each of those 588 cases to the model that drafted its physician-revised
reference, not the model being evaluated. There are 147 per backbone. Excluding
the corresponding group leaves 441 cases per backbone. Grades DR1–DR4 in the
manifest correspond to DR-1–DR-4 in the split file.

The 588-case hybrid benchmark includes the 187-case blinded evaluation subset.
The other 452 of 1,040 hybrid cases are outside this benchmark. The real-world
validation cohort comprises 50 ZOC and 50 ZQ cases; only a sample is public.
The 138-plan clinician audit (118 hybrid, 20 real-world) is distinct from
repeat GLM scoring of 8,256 plans (688 cases × 4 backbones × 3 workflows).

Each image-linked case directory is named by its identifier in the source fundus-image
dataset (EyeQ/EyePACS, OIA-DDR, MMRDR, IDRiD, APTOS 2019); use this name to
retrieve the corresponding image from the original repository. The fundus images
themselves are not redistributed.

The complete dataset will be released upon acceptance.

## Knowledge base

The retrieval knowledge bases are built from the five published Chinese clinical
guidelines cited in the paper. The guideline texts are copyrighted and are not
included here; the `dataset_ids` in the DSLs refer to our own Dify workspace and
must be replaced with your own.

## Citation

A citation will be added once the paper is published.

## License

Code: MIT. Data: CC BY-NC 4.0.
