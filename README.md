# TwinPath

Preference distillation between models with different tokenizers, on two pairs:

| Pair | Teacher | Student |
|---|---|---|
| `7b1b` | Qwen2.5-7B | Llama-3.2-1B |
| `14b8b` | Qwen2.5-14B | Llama-3.1-8B |

For each pair, one command trains and evaluates TwinPath, the CTPD method of [Cross Tokenizer Preference Distillation](https://github.com/dinhtruongng/CTPD) (AAAI 2026) with every weight estimate of its Table 2, and the baselines. It writes the tables next to the paper's numbers, an ablation study and an analysis. Everything uses one fixed seed, 0.

## Run it

Needs Linux, Python 3.12, NVIDIA driver 570 or newer, one or two GPUs with 141 GB (H200), 128 GB of RAM and about 650 GB of free disk. All models are public, so no Hugging Face login is needed.

```bash
git clone https://github.com/Thang1703hrsh/TwinPath.git && cd TwinPath
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m unittest discover -s tests -t .   # 34 tests on the CPU, under a minute
python run.py --pair smoke                  # every stage on a few rows, first check of the GPUs
python run.py --pair 7b1b                   # estimate: 10 hours on two H200
python run.py --pair 14b8b                  # estimate: 2 days on two H200
```

Long runs are best started in `tmux`. `--pair all` runs both pairs. The results of a pair are in `results/<pair>/report.md`, together with the figures and a CSV file per table.

Jobs run side by side on all GPUs of the machine, one GPU per job.

- **Interrupted runs continue.** Run the same command again: finished jobs are skipped.
- **Progress.** Job logs are in `runs/<pair>/logs`, and `runs/<pair>/status.json` lists running, finished and failed jobs.
- **A failed job** stops only the jobs that need it. Fix the cause and run the command again.
- **Plan and reruns.** `--dry-run` prints the job graph. `--redo dpo,eval_dpo` runs the named jobs again; name the jobs that depend on them too.
- **Locations.** Set `TWINPATH_RUNS` to keep checkpoints on another disk, and `HF_HOME` for the model cache.

The GPU stages of this code have not been run on real hardware yet. The unit tests cover the calculations on small random models on the CPU. Run the smoke test first.

## What runs

| Name | Training | Rows in the report |
|---|---|---|
| Teacher after DPO | LoRA on the teacher, lr 1e-5, β 0.3, and a second one with the answers swapped | Table 1 |
| DPO | the SFT student, lr 1e-6, β 0.1, reference: SFT student | Table 1 |
| DPO + chosen likelihood | DPO plus the likelihood of the chosen answer, the control without a teacher | Table 1 |
| TIS-DPO | token weights from the student's own DPO and reversed DPO | Table 1 |
| CTPD | span weights from the teacher's DPO and reversed DPO, reference: SFT teacher | Tables 1 and 2 (Origin) |
| Random, Average, Student est., Teacher-student est. | CTPD with the other weight estimates of the paper | Table 2 |
| CTPD, student reference | CTPD with the SFT student as the reference | Table 3 |
| TwinPath | on-policy rounds over all prompts (below) | Table 1 |
| TwinPath ablation | α 1 and 3, with and without knowledge distillation, joint normalization, pair loss, training on the chosen answers | TwinPath ablation |

All student runs start from the SFT student: full fine-tuning, batch 16, one epoch, cosine schedule with 5% warmup. Training data is [UltraFeedback](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized). Prompts that contain a question of the benchmarks are removed, and pairs whose scores tie are skipped by the pairwise losses.

Benchmarks are the paper's: HellaSwag (10-shot), ARC (25), MMLU (5), TruthfulQA MC2 (0), Winogrande (5) and GSM8K (5), with lm-eval and vLLM. This repository adds IFEval and a reward model ([Skywork-Reward-V2](https://huggingface.co/Skywork/Skywork-Reward-V2-Llama-3.1-8B)) that compares answers on 583 held-out prompts.

## Models

| | 7b1b | 14b8b |
|---|---|---|
| Teacher | Qwen/Qwen2.5-7B-Instruct | Qwen/Qwen2.5-14B-Instruct |
| Student | unsloth/Llama-3.2-1B | unsloth/Meta-Llama-3.1-8B |
| SFT student | erbacher/Llama-3.2-Tulu-3-1B-SFT | allenai/Llama-3.1-Tulu-3-8B-SFT |

The unsloth models are ungated copies of Meta's base models. Both SFT students were fine-tuned on the Tulu 3 SFT mixture. They are SFT models only, so preference training starts where the paper's does. The teacher's DPO and reversed DPO are trained here: CTPD needs both, and I found no published pair for these teachers.

Before any training, the teacher, the student and the SFT student run the six benchmarks. If one of them falls below the paper's six-task average (minus one standard error), the run stops and prints the comparison. Change the model in `configs/<pair>.json`, or use `--skip-check`.

## TwinPath

The student learns on its own answers. At every position where both tokenizers start a token, the teacher before DPO ($T^0$) and after DPO ($T^+$) give the shift $d(w) = \log T^+(w) - \log T^0(w)$ of every next token $w$. The student moves towards

$$q(v) \propto P(v)\,\exp\big(\alpha\, d(w(v)) + k\,(\log T^0(w(v)) - \log P(w(v)))\big),$$

where $P$ is the SFT student and $w(v)$ the shared event that contains token $v$ (`twinpath/events.py`). The decision to stop is handled separately: the probability of ending the answer moves only by the teachers' own shift of stopping. Normalizing all tokens at once instead makes answers longer even where both teachers agree about stopping; that variant is the joint row of the ablation.

α and k are chosen by the reward model on 600 development prompts, with limits on answer length and completion rate. The benchmarks are never used for a choice. TwinPath then trains on all prompts in four rounds, each with new answers from the current student and $P$ fixed.

## Differences from the paper

- The models above replace the paper's, so compare rows within a report first. The paper's numbers are printed next to each row for reference.
- The teacher's DPO uses LoRA (rank 64) instead of full fine-tuning. A full fine-tuning of 14B does not fit on one H200, and both pairs use the same setting.
- The 8B student uses 8-bit AdamW to fit one GPU.
- Answers are cut at 512 tokens, and prompts longer than 512 tokens are dropped. TwinPath samples answers of up to 384 tokens. The paper does not give its limits.
- "Average" divides each CTPD weight by the number of student tokens in its span, following the text of the paper.
- DSKD, ULD and Multi-Level OT of Table 1 are not implemented.

One seed means the tables cannot show the variation between training runs. The intervals in the report cover the choice of benchmark questions only.

## Layout

`run.py` holds the job graph and the scheduler. Each file in `twinpath/` is one stage and explains its method at the top: `data`, `score`, `weights`, `prefs` (DPO, TIS-DPO, CTPD), `sample`, `read`, `dense` (TwinPath), `judge`, `choose`, `evaluate`, `analysis`. Settings are in `configs/`.
