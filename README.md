# ARPM: an Anatomical Relative-Position Module for frozen medical vision-language models

Code, protocol, results and paper sources for

> S. M. T. U. Salahin, "Frozen Medical Vision-Language Models Need Explicit Geometry: An Anatomical Relative-Position
> Module," manuscript, 2026.

Frozen medical VLMs answer questions such as *"Is the spleen to the patient's left of the liver?"* about flipped or
rotated images close to chance. ARPM is a 14.5 M-parameter plug-in that keeps the VLM frozen. It **parses** the
question from the model's hidden states, **grounds** both structures on dense features of the frozen vision encoder,
**computes** the relation in the image or patient frame with an exact dihedral-group (D4) operator, and **fuses** its
verdict with the model's own answer; an applicability gate passes non-spatial questions through unchanged.

## Repository layout

| Path | Contents |
|---|---|
| `arpm/` | Python package: data/question generation (`tsdata.py`, `data.py`, `qa.py`, `text_v22.py`), backbone wrapper (`vlm.py`), encoder feature extraction (`vitfeat.py`), ARPM module (`v2.py`, `ground.py`), first design ARPM-tok (`module.py`), agent baseline (`agent.py`), statistics (`stats.py`), MIRP loader (`mirp.py`) |
| `jobs/` | Experiment runners (`databuild`, `zeroshot`, `probe`, `ground`, `train`, `v2`, `eval`, `smoke`) and `build_kernel.py`, which turns a runner plus `key=value` settings into one self-contained script |
| `analysis/` | Pre-specified analyses (`final_v2.py`, `part3.py`), tables (`make_tables.py`) and figures (`fig_method.py`, `fig_conflict.py`) |
| `protocol/` | The study protocol (`PROTOCOL.md`) and run matrix, with all amendments in the order they were recorded |
| `results/` | Per-run summaries and per-item predictions (`*.jsonl.gz`), item metadata, and the derived statistics used in the paper |
| `paper/` | LaTeX sources (full version, 8-page version, supplement) and compiled PDFs |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Experiments were run on NVIDIA T4 (Qwen2.5-VL-7B, Lingshu-7B; fp16) and L4/A100 GPUs (MedGemma-4B; bf16).
The backbones are downloaded from Hugging Face; MedGemma requires accepting its licence and an access token
(`export HF_TOKEN=...`, passed to a runner as `hf_token=@env:HF_TOKEN`).

## Reproducing the tables and statistics from the released predictions

```bash
python scripts/unpack_results.py               # decompresses results/**/*.gz next to the archives
python analysis/final_v2.py results/final_v2   # primary family (Holm over 7 sets, cluster bootstrap)
python analysis/part3.py                       # declared Part III analyses
python analysis/make_tables.py                 # writes paper/tables/*.tex
```

## Re-running an experiment

Each runner is turned into a single script that embeds the `arpm` package and its settings, then runs on any GPU
machine (outputs go to `./kout`, or `/kaggle/working` on Kaggle). Run these commands from the repository root:

```bash
# 1) build the slice datasets from TotalSegmentator (CPU; reads the public Zenodo archive by HTTP range requests)
#    a) TotalSeg-RP (697 abdomen/thorax/polytrauma subjects), TotalSegmentator-MRI and the MIRP repack
python jobs/build_kernel.py jobs/databuild/run_build.py build/databuild databuild local _gpu=0 jobs=ct,mri,mirp \
    zip_size=23581218285 subjects=@jobs/databuild/ct_subjects.txt
(cd build/databuild && python script.py)
#    b) TotalSeg-RP-New, the unseen-scan test set (530 subjects of other study types)
python jobs/build_kernel.py jobs/databuild/run_build.py build/databuild_new databuild-new local _gpu=0 jobs=ct \
    outname=tsrpnew zip_size=23581218285 subjects=@jobs/databuild/ct_subjects_new.txt
(cd build/databuild_new && python script.py)

# 2) grounding pre-training (Stage A), then the full module, on Qwen2.5-VL-7B
python jobs/build_kernel.py jobs/ground/run_ground.py build/ground ground local model=qwen25vl7b steps=6000 bs=16 layers=7,15,23,31 inp=<dataset dir>
python jobs/build_kernel.py jobs/v2/run_v2.py build/v2 v2 local model=qwen25vl7b layers=7,15,23,31 seed=0 init_ground=ground_head.pt gate=1 inp=<dataset dir>
```
The exact settings of every run in the paper are listed in `protocol/PROTOCOL.md` and `protocol/MATRIX.md`.
Final test-set evaluation in `run_v2.py` is refused unless `final=1` and the frozen design hash are given.

## Protocol

The study followed a written, version-controlled protocol in three parts: pre-registration of the benchmark,
baselines and a first design; a post-hoc final design developed on the development split only and frozen before a
single evaluation on a newly built test set; and declared follow-up experiments. `protocol/PROTOCOL.md` contains
every rule, outcome and amendment. In this public copy, identifiers of private compute accounts and datasets were
replaced with neutral wording; nothing else was changed.

## Data and licences

Code: MIT licence (see `LICENSE`). No images are redistributed. The benchmark is generated from
[TotalSegmentator](https://zenodo.org/records/10047292) (CT, CC BY 4.0) and
[TotalSegmentator-MRI](https://zenodo.org/records/11367005); external evaluation uses
[MIRP](https://huggingface.co/datasets/DanielSantakWolf/MIRP_Your_Other_Left), SLAKE and VQA-RAD under their own
licences. The released prediction files contain item identifiers, question text, labels and model scores only.

## Citation

```bibtex
@misc{salahin2026arpm,
  author = {Salahin, S. M. T. U.},
  title  = {Frozen Medical Vision-Language Models Need Explicit Geometry: An Anatomical Relative-Position Module},
  year   = {2026},
  note   = {Manuscript. Code: https://github.com/TashfikS/An-anatomical-relative-position-module-for-medical-vision-language-models}
}
```
