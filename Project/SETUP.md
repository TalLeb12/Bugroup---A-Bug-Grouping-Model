# Setting up Bugroup on your own computer

This folder holds all the code and data. It has **no trained models** (they are 0.5 to 2.2 GB each, too big
for Git), so the first time you train them yourself. README.md explains the pipeline; this page is only the
steps to get it running.

## 1. Install

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate          Mac/Linux:  source .venv/bin/activate

# PyTorch with GPU support: pick your CUDA version at https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu124

pip install -r Stage1/requirements.txt -r Stage2/requirements.txt -r Stage3/requirements.txt -r Stage3_SyntheticData/requirements.txt -r Stage4/requirements.txt -r Stage5/requirements.txt
pip install streamlit          # only for the browser interface
```

**The LLM.** The default is Ollama, free and local: install it from https://ollama.com, then
`ollama pull qwen2.5:7b`, and keep it running. For Claude or OpenAI, copy `api_keys.env.example` to
`api_keys.env` and paste your key there. `api_keys.env` is in `.gitignore`: never commit it.

## 2. Train the models (once)

Each command saves its model under that stage's `saved_models/` folder, with the name the pipeline looks for.
The transformers want a GPU; the comments say roughly what each one does.

```bash
# Stage 1: triage, trained on the Minecraft dataset (bugs / spam / missing info)
cd Stage1
python -m stage1a_classifier.train --model transformer --data data/minecraft/minecraft_reports.csv --save-as minecraft_transformer
cd ..

# Stage 2: the embedder for finding duplicates, fine-tuned on GitBugs
cd Stage2
python -m stage2a_embedder.train --model transformer --save-as bge_base_finetuned
cd ..

# Stage 3: the root-cause classifier, from the synthetic Minecraft data (makes LLM calls)
cd Stage3
python -m root_cause.train --game minecraft
cd ..

# Stage 4: severity, trained on Eclipse and Mozilla
cd Stage4
python -m severity.train --model transformer
cd ..
```

Stage 5 has nothing to train. The quick baseline models can be made in one go with
`python run_pipeline.py --setup`.

## 3. Check and run

```bash
python run_pipeline.py --check --game minecraft    # is everything in place?
python run_pipeline.py --game minecraft            # the whole pipeline on your reports
python run_pipeline.py --ui                        # the same in the browser
```

## 4. Test the whole pipeline

`test_dataset/` holds 200 real Minecraft reports with the right answers for every stage
(see `test_dataset/README.md`).

```bash
python evaluate_all.py                      # all five stages, then the scores
python evaluate_all.py --compare RUN_A RUN_B    # two runs side by side
```

Each run gets its own folder in `test_dataset/runs/` (not in Git). Read `evaluation.md` there.

## What is not in this folder, and why

| Left out | Why | How to get it |
|---|---|---|
| `saved_models/` in every stage | too big for Git | step 2 above |
| `results/`, `results_expected/`, `test_dataset/runs/` | outputs of earlier runs | run the commands again |
| `cache/` folders | saved LLM answers from earlier runs | made again on the first run (more LLM calls) |
| `api_keys.env` | your private keys | copy `api_keys.env.example` |

## Where the data came from

All data is included, raw downloads too, so nobody has to download it again. To download fresh copies:

| Data | Command |
|---|---|
| Stage 1 Minecraft dataset | `cd Stage1`, then `python tools/collect_mojira.py`, `python tools/collect_feedback.py`, `python tools/build_minecraft_dataset.py` |
| End-to-end test set | `cd test_dataset`, then `python collect_test_data.py`, `python build_test_set.py` |
| Stage 3 synthetic data | `cd Stage3_SyntheticData`, then `python -m stage3_synthetic.build --game minecraft` |

DATA_SOURCES.md describes the public datasets for Stages 2 and 4 (GitBugs, Eclipse and Mozilla). The Minecraft data comes from Mojira (bugs.mojang.com) and feedback.minecraft.net; see Stage1/README.md and test_dataset/README.md.
