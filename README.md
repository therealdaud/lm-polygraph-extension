# LM-Polygraph: Reproduction and Extension

Course project for NLP (CAI 5307 / CAP 4641), University of South Florida, Fall 2026.
Team: Daud Ahmad Nisar, Tangil Khondaker, Aref Khondaker.

We reproduce the LLaMA-2-7B results (Table 3 and Table 6) of

> Fadeeva et al. (2023). *LM-Polygraph: Uncertainty Estimation for Language Models.* EMNLP 2023 System Demonstrations. [arXiv:2311.07383](https://arxiv.org/abs/2311.07383)

and extend them by running the same experiments on **LLaMA-3.1-8B**, asking whether the ranking of uncertainty-estimation (UE) methods carries over to a newer model.

## Repository contents

```
notebooks/
  lm_polygraph_paper_prompts_v4_1.ipynb   # FINAL experiments: paper's 2023 prompts, both models, all 6 datasets
  lm_polygraph_runs_v3_1.ipynb            # earlier runs with LM-Polygraph v0.7.0's built-in prompts (prompt-sensitivity comparison)
results/
  paper_prompts/                          # final results (both models, all 6 datasets)
    prr_long.csv                          #   PRR of every method x dataset x metric x model, with 95% bootstrap CIs
    quality.csv                           #   average ROUGE-L / BERTScore per run, empty outputs, copy rate, output length
    repro_vs_paper.csv                    #   LLaMA-2 PRR next to the paper's Table 3
    rank_consistency.csv                  #   Spearman correlation of method rankings, LLaMA-2 vs LLaMA-3.1
    prompt_sensitivity.csv                #   same model and examples, 2023 prompt vs v0.7.0 prompt
  v070_prompts/                           # LLaMA-2 runs with v0.7.0's prompts (CoQA, XSum, WMT14 De-En)
  run_history/                            # wall-clock time of each run (used for the compute numbers)
  summary.md                              # reproduction and extension tables (generated)
scripts/
  make_tables.py                          # rebuilds the summary tables from the CSVs (no GPU needed)
```

## Option 1: check our numbers without a GPU (about 1 minute)

```bash
pip install pandas scipy
python scripts/make_tables.py
```

This reads `results/paper_prompts/prr_long.csv` and `quality.csv`, rebuilds `repro_vs_paper.csv` and `rank_consistency.csv`, and prints the reproduction and extension tables (also written to `results/summary.md`).

## Option 2: rerun the experiments (Google Colab)

### Requirements

- **Google Colab Pro** with an **NVIDIA L4 (24 GB)** or A100 runtime. A T4 (16 GB) is too small for LLaMA-3.1-8B in 16-bit.
- A **Hugging Face account** with approved access to both gated models:
  [meta-llama/Llama-2-7b-hf](https://huggingface.co/meta-llama/Llama-2-7b-hf) and
  [meta-llama/Llama-3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B).
  Approval usually takes minutes to a few hours.
- A Hugging Face **Read** access token, saved as a Colab secret named **`HF_TOKEN`** (key icon in Colab's left sidebar, with notebook access turned on). Never paste the token into a cell.
- Google Drive: results take only a few MB per run. Models download to the Colab machine, not to Drive.

Everything else (LM-Polygraph v0.7.0 from its git tag, `transformers<5`) is installed by the notebook.

### Steps

Open `notebooks/lm_polygraph_paper_prompts_v4_1.ipynb` in Colab (File → Upload notebook, or open from GitHub).

1. **Runtime → Change runtime type → L4 GPU.**
2. Run **Cell A** (about 3 minutes). It mounts Google Drive, installs LM-Polygraph v0.7.0 and applies our fixes. It should print `GPU: NVIDIA L4`, `methods: 17`, `attention weights off; attention = sdpa` and `hidden states off (greedy + sampling)`.
3. **Runtime → Restart session.** Do not rerun Cell A after the restart.
4. Run **Cell B**. Both models must print `access OK`. `NO ACCESS` means the token or the model approval is missing.
5. Run **Cell C** (defines `run()`), then **Cell P**, which builds the paper-prompt datasets in Drive the first time (about 5 minutes) and only checks them afterwards. Each printed input should start with the 2023 instruction (e.g. "Summarize the text in a one-sentence headline").
6. Optional: run the **smoke test** cell (3 examples per dataset, about 10 minutes) before the long runs.
7. Run the `run(...)` cells in **Cell E**, one cell at a time. Finished runs are skipped automatically, so rerunning a cell never repeats work.
8. Run **Cell F** to build the result CSVs in `MyDrive/lm_polygraph_runs/paper_prompts/results/`.
9. **Runtime → Disconnect and delete runtime** when done (an idle GPU still uses compute units).

After a disconnect the machine is wiped: start again from Cell A. After only a session restart, start from Cell B.

### Runs and measured times (L4, 300 examples unless noted)

| Dataset | Examples | LLaMA-2-7B | LLaMA-3.1-8B |
|---|---|---|---|
| CoQA (first question of each story) | 500 | ~1 h | ~1.5 h |
| XSum | 300 | 134 min | ~3 h |
| WMT14 De-En | 300 | ~2 h | 149 min |
| WMT14 Fr-En | 300 | 123 min | 148 min |
| bAbI QA | 1,000 (full test split) | 90 min | 178 min |
| AESLC | 300 | 73 min | 88 min |

All 12 runs take roughly 25 GPU-hours in total. We split them across two Colab Pro accounts (about 1.9 compute units per hour, 100 units each) by having both accounts write to one shared Drive folder: one person ran the `llama2` cells and the other the `llama31` cells. `run()` writes a `RUNNING.txt` lock so the same run is not started twice.

### Prompt-sensitivity comparison (optional)

`notebooks/lm_polygraph_runs_v3_1.ipynb` runs LLaMA-2 with v0.7.0's built-in prompts (CoQA, XSum, WMT14 De-En). Its results go to `MyDrive/lm_polygraph_runs/runs/`; Cell F of the v4.1 notebook reads them to build `prompt_sensitivity.csv`. It uses the same setup steps (Cell A → restart → B → C → run cells → F).

## What the notebook changes in LM-Polygraph v0.7.0

None of these change the generated text.

| Change | Why |
|---|---|
| LM-Polygraph **v0.7.0** from its git tag, **transformers < 5** | v0.7.0 crashes on transformers 5; v0.7.0 is needed for LLaMA-3.1 |
| Only our **17 method variants** | the default list (~50 methods) takes hours |
| Models loaded in **16-bit** (`torch_dtype="auto"`) | the loader defaulted to 32-bit, which does not fit on the GPU |
| Quality metrics = **ROUGE-L + BERTScore** only | the paper's metrics; the default extra metric models ran out of memory |
| Attention weights and hidden states **off**, SDPA attention | out-of-memory crashes on long XSum articles; none of our 17 methods use them |
| Decoding pinned to the paper's Appendix B (greedy + 10 samples, temperature 1.0, top-p 1.0) | LLaMA-3.1's own generation config would otherwise turn sampling on |
| Paper-era **prompts restored** from the LM-Polygraph repository (commit `07378386`, Nov 9, 2023) | v0.7.0's preprocessed datasets use different prompts than the paper |

## Deviations from the paper

1. Only LLaMA-2-7B is reproduced (no Vicuna).
2. 300 random examples (seed 1) for XSum, AESLC, WMT14 De-En and WMT14 Fr-En; bAbI uses v0.7.0's full test split (1,000 rows; the paper reports 200).
3. **CoQA:** we use the first question of each of the 500 test stories, because those questions do not depend on earlier conversation turns. The paper's code asked every question of these stories (about 7,983 prompts) without earlier turns.
4. LM-Polygraph v0.7.0 (2026) instead of the paper's November 2023 code, with the fixes above.
5. **Newline stop rule:** v0.7.0 stops generating at the first newline; the 2023 code did not. We kept it: it truncated 464 of 500 CoQA answers, but removing it made CoQA much worse (the model invents further Question/Answer turns) and did not fix XSum. Both models use the same rule, so the extension comparison is unaffected. It occasionally produces empty outputs (5 on LLaMA-2 XSum, 1 on WMT14 De-En).
6. XSum does not reproduce: LLaMA-2 copies the article's first sentence (97% of output 3-grams), so confident outputs are the worst ones and PRR ≤ 0 for every method.

## Main results

See `results/summary.md` for the full tables.

- **Reproduction:** the paper's conclusions hold qualitatively. White-box methods (MSP, Perplexity) are best on QA and translation, no black-box method is consistently best, and summarization is hardest. QA and translation reproduce well; XSum does not.
- **Extension:** method rankings transfer to LLaMA-3.1 on QA and translation (Spearman ρ = 0.80–0.94 on ROUGE-L) but not on summarization (AESLC 0.64, XSum −0.36). LLaMA-3.1 improves output quality on every dataset, and on AESLC it makes black-box methods useful (PRR ≈ 0.15–0.19 vs ≈ 0 for LLaMA-2).

PRR is `prr_normalized` from LM-Polygraph, which is the paper's Eq. 2: 1 = perfect, 0 = random, below 0 = worse than random.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `CUDA out of memory`, GPU shows 14.6 GiB or 22 GiB on XSum | You are on a T4, or Cell A's fixes are missing. Switch to L4/A100 and rerun from Cell A |
| `Finished in 0.0 min, exit code 2` | The machine was reset; rerun Cell A, restart, then B, C, P |
| `NameError: name 'run' is not defined` | Run Cell B and Cell C again |
| `Skipping: this run was started …` | Another session is running it. If that session crashed, delete the `RUNNING.txt` it names |
| `NO ACCESS` in Cell B | Request access to both Llama models and check the `HF_TOKEN` secret |
