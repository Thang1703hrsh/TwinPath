# TwinPath

Preference distillation between models with different tokenizers, on two pairs:

| Pair | Teacher | Student |
|---|---|---|
| `7b1b` | Qwen2.5-7B | Llama-3.2-1B |
| `14b8b` | Qwen2.5-14B | Llama-3.1-8B |

Each pair has three candidates. **TwinPath (dense)** learns on answers of the student and of the teacher, **TwinPath (spans)** uses labeled pairs, and **TwinPath (dense, then spans)** does one after the other. The runner selects a candidate for each pair on development data. The full study also trains [CTPD](https://github.com/dinhtruongng/CTPD) (AAAI 2026), its Table 2 variants and matched baselines. A [light run](#light-run) of `7b1b` has been measured. The full study has not.

## Run it

The target is Linux with Python 3.12, NVIDIA driver 570 or newer and 128 GB of RAM per server, on one server with one or two H200 GPUs or on [two servers](#two-servers) with one H200 each. Reserve space for the model cache, student checkpoints and intermediate files. Each repeat keeps a separate set of checkpoints. Peak disk use and runtime for this revision are unmeasured.

Use this working copy on the server. Start with a fresh `TWINPATH_RUNS` directory for this revision. The scheduler reuses completed jobs by name and does not detect changes to the code, settings or model weights.

```bash
cd TwinPath-2node
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export TWINPATH_RUNS="$PWD/runs/matched-study"
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -t .
python run.py --pair smoke
python run.py --pair light --dev-only
```

Inspect `$TWINPATH_RUNS/light/select_final.json`. The fields `diagnostics`, `controls` and `table` show teacher and student comparisons, selected baseline rates, and the reasons each candidate passed or failed. Running `python run.py --pair light` in the same environment resumes with the two benchmarks and test comparisons. The light study skips the student reverse adapter and student score passes used only by the extra ablations.

For the full pairs, use the same two stages with the appropriate pair name.

```bash
python run.py --pair 7b1b --dev-only
python run.py --pair 14b8b --dev-only
```

`--dev-only` trains the candidates and the matched KD control, tunes the baselines and stops before benchmark or test evaluation. Inspect `$TWINPATH_RUNS/<pair>/select_final.json` and freeze the evaluation plan before running the full comparison. Use the same run directory to resume. The commands below skip the threshold on the paper's starting models and still report their benchmark scores.

```bash
python run.py --pair 7b1b --skip-check
python run.py --pair 14b8b --skip-check
```

`--pair all` runs both pairs sequentially. `--train-seed 1` or `--train-seed 2` repeats training with independent initialization of the adapters, training order and training draws. The evaluation seed and data splits stay fixed. Seed 0 uses the pair name and the other runs use names such as `7b1b-seed1` under both `TWINPATH_RUNS` and `results/`. Each report describes one training run.

Jobs run side by side on all GPUs, one GPU per job, including the GPUs of a `--worker` server.

- **Interrupted runs continue.** Run the same command again: finished jobs are skipped.
- **Progress.** Job logs are in `$TWINPATH_RUNS/<pair>/logs`, and `$TWINPATH_RUNS/<pair>/status.json` lists running, finished and failed jobs.
- **A failed job** stops only the jobs that need it. Fix the cause and run the command again.
- **Plan and reruns.** `--dry-run` prints the job graph. `--redo dpo,eval_dpo` runs the named jobs again. Include every downstream job whose inputs changed.
- **Locations.** Set `TWINPATH_RUNS` to keep checkpoints on another disk, and `HF_HOME` for the model cache.

The smoke test (before the teacher's path was added) and most jobs of the light run have completed on L40S and H100 GPUs. The 14B → 8B pair has never been run. Run the smoke test first.

## Two servers

The study also runs on two servers with one H200 each. Every job still uses one GPU, so the jobs and their settings are the same as on one server with two GPUs. Server A coordinates. It holds the job graph, logs, markers and all results, runs the CPU jobs, and starts GPU jobs on server B over ssh.

Prepare both servers:

1. Create the environment of [Run it](#run-it) on both, at the same path as on A. Before it starts, `run.py` copies this repository to B. It stops if the code, the Python version or a package pinned in `requirements.txt` differs. Other package differences are printed.
2. Allow A to log in to B by ssh with a key and no password prompt. Connect once by hand to accept the host key of B.
3. Install `rsync` on both servers. If A needs a Hugging Face login, log in on B as well.

```bash
# On server A, inside tmux or screen. Stopping this command stops the jobs on both servers.
export TWINPATH_RUNS=/data/twinpath-runs
python run.py --pair smoke --worker gpu-b
python run.py --pair light --dev-only --worker gpu-b
python run.py --pair 7b1b --dev-only --worker gpu-b
python run.py --pair 14b8b --dev-only --worker gpu-b
```

`gpu-b` is the ssh name of server B, such as `me@10.0.0.2`. Append `:0` to choose its GPU. Use the same `--worker` to resume a run. Without it, the remaining jobs run on A alone. The models and datasets are downloaded on both servers before the first job.

- **Run folder.** If B sees the run folder of A at the same path, on NFS or a cluster file system, B works in it directly. Otherwise B keeps a copy at that path. Before each job on B, rsync updates the copy, and afterwards it brings back the files that the job created or changed. `run.py` tests which case applies, and `--storage shared` or `--storage copy` requires one. A copy works with one GPU on B and needs as much free disk space as A. Each output crosses the network about once.
- **Placement.** A GPU job takes a free GPU, preferring the server that produced most of its inputs. CPU jobs run on A.
- **Paths and access.** `--worker-dir`, `--worker-runs` and `--worker-python` set the repository, the run folder and the Python on B when they differ from A. `--worker-setup 'export HF_HOME=/data/hf'` runs shell commands before each command on B. `--ssh 'ssh -p 2222 -i ~/.ssh/twinpath'` changes the ssh command.
- **Shared folders on NFS.** A job waits 90 seconds before it uses files written on the other server, because NFS clients can cache directory listings for that long. File systems that show new files at once can use `--settle 0`.
- **Failures.** If the ssh connection breaks, the job on B stops and counts as failed. Run the same command again to resume. A copy on B belongs to one run folder of A, and `run.py` refuses a copy left by another run. `--redo` and the removal of intermediate checkpoints also apply to the copy.
- **Status.** The tests in `tests/test_cluster.py` replace ssh with a local shell on one machine. The two-server mode has not run on real servers. Run the smoke test first.

## Hugging Face Hub

`--hub NAME` uploads checkpoints and results to the Hugging Face user or organization `NAME` while the study runs. Each checkpoint is uploaded as soon as its job finishes, so it survives the loss of a server. Log in once on the coordinating server with a token that can write: `huggingface-cli login`. Server B needs no token for uploads. `run.py` checks the login and the namespace before the first job.

```bash
python run.py --pair all --dev-only --worker gpu-b --hub NAME
python run.py --pair all --skip-check --worker gpu-b --hub NAME
```

| `--hub-models` | Uploaded checkpoints | Size per run, `7b1b` / `14b8b` |
|---|---|---|
| `twinpath` | `tp_main`, `tp_span`, `tp_full`, `tp_kd` and the teacher's DPO adapter `teacher_pos` | about 10 GB / 65 GB |
| `final` (default) | those, and `dpo`, `dpo_nll`, `ctpd_origin`, `ctpd_nll` at the learning rate chosen on dev, and `tisdpo` | about 25 GB / 145 GB |
| `all` | every trained checkpoint except those between rounds | about 80 GB / 500 GB |

- **Names.** One model repository per checkpoint, named after the pair and the run: `NAME/Llama-3.2-1B-twinpath-7b1b-tp_main`, `NAME/Llama-3.1-8B-twinpath-14b8b-dpo_lr2`, or `NAME/Qwen2.5-7B-Instruct-twinpath-7b1b-teacher_pos` for the LoRA adapter. Student names start with Llama, as the Llama licences ask of derived models. A repeat with `--train-seed 42` adds `-seed42` after the pair. Each repository gets a model card with the pair, the seed, the starting model and its revision, and `training.json`.
- **Results.** The dataset repository `NAME/twinpath-<run>-results` receives the report and tables of `results/<run>/`, the development choices, the reward judgments and answers, the benchmark scores, the training summaries, the settings and the time of each job. Data files, paths, logs and server names are not uploaded. It is uploaded after `select_final` in a `--dev-only` run and again after `analysis`.
- **Privacy.** New repositories are private. `--hub-public` creates them public. The visibility of an existing repository does not change.
- **Scheduling.** Uploads run on the coordinating server, one at a time, beside the CPU jobs, and no job waits for them. A failed upload is reported like a failed job. Run the same command again to retry it.
- **Repeats.** An upload is one commit, so an interrupted upload leaves the repository unchanged. Uploading again replaces the files. After `--redo tp_main`, also redo `hub_tp_main`.
- **Storage.** The Hub limits the private storage of an account by plan. The sizes in the table are estimates from bfloat16 weights.

## Light run

The results below describe the original pilot. The revised experiment uses matched rounds, a second two-path setting and automatic baseline tuning. The original test prompts have already informed the redesign. Treat a repeat on those prompts as exploratory and use fresh questions for confirmatory claims.

Qwen2.5-7B → Llama-3.2-1B on 7,303 training prompts (`configs/light.json`), 2026-12-15, one training seed. Win rates come from the reward model on the 443 test prompts, with a standard error of about 2.3 points. The choice was frozen on the development prompts before the test was read once.

| Model | Win vs SFT | vs CTPD | vs CTPD + likelihood | vs DPO + likelihood | Answers ended | TruthfulQA | Winogrande |
|---|---:|---:|---:|---:|---:|---:|---:|
| SFT student | – | 49.2 | 45.7 | 44.1 | 98.2 | 44.58 | 62.35 |
| DPO (lr 1e-6) | 54.5 | 56.1 | 55.4 | 53.4 | 95.5 | 45.43 | 61.80 |
| DPO + likelihood (lr 5e-6) | 55.9 | 55.9 | 53.5 | – | 94.6 | 47.15 | 61.80 |
| CTPD (lr 1e-6) | 50.8 | – | 50.6 | 44.1 | 90.1 | 47.48 | 61.88 |
| CTPD + likelihood (lr 5e-6) | 54.3 | 49.4 | – | 46.5 | 90.7 | **49.76** | 62.19 |
| TwinPath, dense then spans (chosen by the rule) | 64.0 | 69.3 | 66.9 | 61.9 | 92.6 | 45.99 | 61.64 |
| TwinPath, dense | **74.6** | **74.3** | **73.6** | **68.6** | 88.9 | 47.70 | 61.88 |
| Dense without the teacher's DPO, one round | 66.8 | 69.5 | 65.1 | 64.3 | 86.0 | 47.39 | 60.69 |

- **Answers:** both TwinPath models win against every control by more than the sampling error, also at equal length.
- **Benchmarks:** they do not beat CTPD. On TruthfulQA the dense model is level with CTPD (+0.21, 95% interval −1.26 to +1.68) and below CTPD + likelihood (−2.07, −3.69 to −0.44). Winogrande separates no method.
- **The effect of teacher DPO remains uncertain.** The teacher after DPO wins 49.0% ± 1.9 against the teacher before it. With one round each, the student with the shift wins 50.9% ± 2.0 against the one without it. Ordinary distillation could explain much of the observed gain.
- **Dense settings were chosen by hand.** The two-path setting had the highest development win rate, but ended 87.3% of its answers against 97.0% for SFT, and its median length was 2.03 times that of SFT. Both are outside the limits. The automatic first selection would have rejected it. The final rule was applied unchanged and chose the model above, because the dense model fails the completion limit.
- **Cost:** TwinPath also generates teacher answers, which DPO and CTPD do not need.
- **Learning rates.** Each control had two rates on this data and the better one on development data is shown. Both rates now run automatically in the light and full studies. The light teacher still uses `5e-5`. The separate span jobs now use `1e-6` to reduce the size of the second-stage update.

## What runs

| Name | Training | Rows in the report |
|---|---|---|
| Teacher after DPO | LoRA on the teacher, lr 1e-5, β 0.3, and a second one with the answers swapped | Table 1 |
| DPO | the SFT student, β 0.1, development-selected rate | Table 1 |
| DPO + chosen likelihood | DPO plus the likelihood of the chosen answer, the control without a teacher | Table 1 |
| TIS-DPO | token weights from the student's own DPO and reversed DPO | Table 1 |
| CTPD | span weights from the teacher's DPO and reversed DPO, reference: SFT teacher | Tables 1 and 2 (Origin) |
| CTPD + chosen likelihood | original CTPD margin with the same mean chosen negative log likelihood as the span candidate | Table 1 |
| Random, Average, Student est., Teacher-student est. | CTPD with the other weight estimates of the paper | Table 2 |
| CTPD, student reference | CTPD with the SFT student as the reference | Table 3 |
| TwinPath (`tp_main`) | dense training on both paths, two rounds in light and smoke, four in the full study | Table 1 |
| Matched KD (`tp_kd`) | same rounds, prompts, optimizer and schedule with the teacher before DPO | Table 1 |
| TwinPath (dense, then spans) (`tp_full`) | the span loss started from `tp_main`, which is also its reference | Table 1 |
| TwinPath (spans) (`tp_span`) | teacher-weighted DPO with a frozen student reference and chosen likelihood | Table 1 |
| TwinPath ablation | α 1 and 3 with and without knowledge distillation, bounded shifts with lower learning rate, single paths, both paths, plain likelihood of the teacher's answers (`tp_nll`), joint normalization, pair loss, training on the chosen answers | TwinPath ablation |

The students start from supervised fine-tuning (SFT) checkpoints. The labeled runs use full fine-tuning for one epoch, batch size 16 and a cosine schedule with 5% warmup. The data comes from [UltraFeedback](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized). Cleaning excludes prompts flagged in the benchmark overlap file. Preference training on labeled pairs skips score ties.

The six benchmarks are HellaSwag (10-shot), ARC (25), MMLU (5), TruthfulQA MC2 (0), Winogrande (5) and GSM8K (5), with lm-eval and vLLM. The study adds IFEval, [Skywork-Reward-V2](https://huggingface.co/Skywork/Skywork-Reward-V2-Llama-3.1-8B) and an evaluation against the original preference labels. The first 800 cleaned, shuffled held-out prompts are for calibration, the next 600 for development, and the remainder for testing. Consult `data/info.json` for actual counts. The smoke test uses smaller splits.

## Models

| | 7b1b | 14b8b |
|---|---|---|
| Teacher | Qwen/Qwen2.5-7B-Instruct | Qwen/Qwen2.5-14B-Instruct |
| Student | unsloth/Llama-3.2-1B | unsloth/Meta-Llama-3.1-8B |
| SFT student | vukien2301/llama-3.2-1b-deita-sft-student | xsample/Llama-3.1-MIG-Tulu-3-8B-SFT |
| Public DPO model (reference only) | rshwndsz/Llama-3.2-1B-SFT-DPO-bm-v2 | li-muyang/zephyr-8b-dpo-full |

Scores of these models next to the paper's rows, measured on 2026-12-15 with `twinpath/evaluate.py`. The standard error is about 1.5 points on TruthfulQA and 1.1 to 1.4 on Winogrande.

| Pair | Model | Revision | TruthfulQA | Paper | Winogrande | Paper |
|---|---|---|---|---|---|---|
| 7b1b | Teacher | `a09a35458c70` | 64.81 | 56.37 | 74.90 | 75.77 |
| 7b1b | Student | `9535bd9b1d1d` | 37.69 | 37.66 | 62.27 | 62.75 |
| 7b1b | SFT student | `5900e0a4fa80` | 44.66 | 41.17 | 62.51 | 62.87 |
| 7b1b | Public DPO model | `8124cde73496` | 45.82 | 41.79 | 62.67 | 63.30 |
| 14b8b | Teacher | `cf98f3b3bbb4` | 68.97 | 58.51 | 79.64 | 80.58 |
| 14b8b | Student | `e9a141a2091e` | 45.15 | 45.19 | 77.51 | 77.43 |
| 14b8b | SFT student | `0deaf1b0b334` | 54.86 | 51.72 | 77.58 | 77.42 |
| 14b8b | Public DPO model | `f49ba188b6a1` | 56.84 | 52.16 | 78.61 | 78.31 |

- Every score is above the paper's or within one standard error of it. HellaSwag, ARC, MMLU and GSM8K have not been measured for these models. The `check` job measures all six for the teacher, student and SFT student.
- The SFT students were chosen by these two scores, among 16 public SFT models for 1B and 12 for 8B. Their own rows are therefore slightly optimistic. All methods start from the same checkpoint, so comparisons between methods are unaffected.
- The public DPO models are for reference. The pipeline neither downloads nor evaluates them, and the DPO row of a report is always the model trained here from the same SFT student as TwinPath and CTPD. The 8B model is the only one of 10 measured that is above the paper's DPO row on both benchmarks. The 1B model has the highest mean of the 6 measured, and none of those is above the paper's row on both. The 8B model was trained on `HuggingFaceH4/ultrafeedback_binarized`, and its card names no SFT stage. The 1B model has no card, so its training data is unknown.
- The training data of the 1B SFT student ([Deita 10k](https://huggingface.co/datasets/HuggingFaceH4/deita-10k-v0-sft)) contains 36 of the 817 TruthfulQA questions. Without them its score is 44.77. The data of the 8B SFT student ([50K from Tulu 3](https://huggingface.co/datasets/xsample/tulu-3-mig-50k)) contains two generic ones, such as "Who are you?".
- The 1B SFT student closes its answers with `<|eot_id|>` but declares only `<|end_of_text|>` as its end token. `END_TOKENS` in `twinpath/text.py` corrects this.
- `revisions` in `configs/defaults.json` pins the six models above to the full commits of the revisions in the table. `python -m twinpath.download --pairs 7b1b,14b8b` stores those commits, the reward model and the datasets in the Hugging Face cache, and every stage loads the pinned commit. The reward model, the smoke-test models and the datasets use their latest revision.

The unsloth models serve as base-model comparisons. Both students start preference training from the listed SFT checkpoints. CTPD uses two adapters trained here from each Qwen Instruct teacher, one with the original preference labels and one with reversed labels.

By default, a full run checks the starting models against the paper before training. It stops if any starting model falls more than one standard error below its paper average. The commands above keep the configured checkpoints fixed and bypass this check.

## TwinPath

### Preference transfer on labeled spans

`tp_span` reuses three token score caches. They contain the initial teacher, the teacher after DPO and the initial student. For a span covering the same bytes on both sides, let $z$ be the mean change in teacher log probability per teacher token after DPO. Give its student tokens evidence $e = s \tanh(z / 0.3)$ with $s=+1$ for the chosen answer and $s=-1$ for the rejected one.

Center the evidence over eligible student tokens separately for each answer. The weights are $w_i = 1 + 0.25 (e_i - \bar e)$. They lie in $[0.5,1.5]$ and sum to the student answer length. Shared prefixes, spans crossing the prefix, end tokens and unmatched tails retain unit weight. These choices protect the total weight of each answer. They cannot guarantee length-neutral behavior.

For an answer $y$, use $r(y)=\sum_i w_i \log(\pi_\theta(y_i\mid h_i)/P(y_i\mid h_i))$, where $P$ is the frozen SFT student. Minimize

$$-\log \sigma(0.1 [r(y^+) - r(y^-)]) - \frac{1}{|y^+|}\sum_i \log\pi_\theta(y_i^+\mid h_i^+).$$

With zero teacher shift the objective reduces to `dpo_nll`. The second control, `ctpd_nll`, preserves the original CTPD margin and applies the same unweighted chosen loss to every retained student token, including tokens beyond the last complete aligned span.

### Dense transfer on two paths

The student minimizes reverse KL on its cached answers and forward KL on teacher answers rewritten in student tokens. These are local losses on sampled prefixes. The teacher approximates the target, and student samples stay fixed within a round.
 Where both tokenizers start a token, the teacher before DPO ($T^0$) and after DPO ($T^+$) give the shift $d(w) = \log T^+(w) - \log T^0(w)$ for each recorded event $w$. The student moves towards

$$q(v) \propto P(v)\,\exp\big(\alpha\, d(w(v)) + k\,(\log T^0(w(v)) - \log P(w(v)))\big),$$

where $P$ is the SFT student and $w(v)$ the shared event containing token $v$ (`twinpath/events.py`). This formula describes the tilt before smoothing and separating the stop decision. The cache stores up to 128 events per position, including the stop event and the student's sampled event. For $k=0$ the unlisted events have zero tilt. With knowledge distillation, their aggregate mass is estimated from the remaining probabilities of both teachers and the reference. The student reference determines their relative odds. The stop decision uses its own log odds update, which limits the influence of large shifts among continuing tokens.

Two settings compete on the same first-round samples at `1e-5`. `tp_twin` uses the original two paths. `tp_twin_stop` averages its stopping probability with the frozen SFT student's stopping probability, preserving the relative probabilities among continuing tokens and among stop tokens. The 50% weight is an experimental choice. The other grid settings serve as single-path ablations in the full study.

With α = k = 1, the teacher terms in the tilt cancel algebraically to a target based on the post-DPO teacher. To measure the contribution of teacher DPO, `tp_kd` uses the pre-DPO teacher for both sampling and the complete top-k calculation. Both branches share the initial student rollout. From round two each samples its own previous checkpoint. Both train on the intersection of usable prompt IDs with the same update schedule. Answer lengths and training token counts may differ. This comparison measures the combined effect of DPO on the teacher's samples and distributions. It cannot isolate the effect of the probability shift alone.

### Selection and evidence

1. Each comparison records ordinary wins, wins adjusted for character length and wins with completion taking priority. The last metric awards a completed answer the win over a capped answer. Otherwise it uses the reward. Ranking uses the lowest of the three rates. Relative to SFT, median length must be between 0.5× and 2×, completion may fall by at most five percentage points, and the share of answers up to five tokens may rise by at most five points.
2. `select.json` selects a two-path pilot against SFT. Each baseline family (DPO, DPO + NLL, CTPD, CTPD + NLL) also competes against SFT at `1e-6` and `5e-6`. If both trials in a family fail the checks, the best score is retained with a flag. TIS-DPO uses matched forward and reverse scorers at the first rate.
3. `select_final.json` ranks `tp_main`, `tp_span` and `tp_full` by their worst development result against SFT and the four tuned baselines. `chosen` is null when no candidate passes. Otherwise the checkpoint is `models/<chosen>`. `ahead of all controls on dev` describes those five opponents. The separate `tp_main vs tp_kd` diagnostic tests the contribution of teacher DPO.
4. `results/<pair>/report.md` shows all candidates. `controls.csv` records each trial. `head_to_head.csv` includes direct teacher and student comparisons, `label_agreement.csv` compares gains in preferred-answer log odds against CTPD and KD, and `differences.csv` gives paired benchmark differences. The reward model is shared between development and test. The six-task average is available only for runs with all six tasks.

Report all training seeds, completion rates, answer lengths and training costs. A development lead alone is insufficient evidence of an improvement over CTPD. Check the held-out comparison, the two controls with chosen supervision and the paired benchmark intervals before drawing conclusions.

## Differences from the paper

- The models above replace the paper's, so compare rows within a report first. The paper's numbers are printed next to each row for reference.
- The teacher's DPO uses LoRA (rank 64) instead of full fine-tuning. A full fine-tuning of 14B does not fit on one H200, and both pairs use the same setting.
- The 8B student uses 8-bit AdamW to fit one GPU.
- Answers are cut at 512 tokens, and prompts longer than 512 tokens are dropped. TwinPath samples up to 384 tokens from the student and 768 from the teacher. The paper does not give its limits.
- "Average" divides each CTPD weight by the number of student tokens in its span, following the text of the paper.
- DSKD, ULD and Multi-Level OT of Table 1 are not implemented.

Intervals in a report describe variation over benchmark questions or preference prompts within one seed.

## Layout

`run.py` holds the job graph and the scheduler, which also starts jobs on other servers through `twinpath/remote.py` and uploads to the Hugging Face Hub through `twinpath/hub.py`. Each file in `twinpath/` is one stage and explains its method at the top: `data`, `score`, `weights`, `prefs` (DPO, TIS-DPO, CTPD), `sample`, `read`, `dense` (TwinPath), `judge`, `choose`, `evaluate`, `analysis`. Settings are in `configs/`.
