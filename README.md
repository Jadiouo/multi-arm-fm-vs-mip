# When all the arms take the same side

![MuJoCo render of the simulated task: four planar arms, each passing its own bar on the same side on the way to its own goal.](docs/assets/narm_mujoco.png)

A solo simulation study comparing two robot-learning policies, flow matching and a two-step regression policy (MIP), on teams of 1 to 8 planar arms, with the analysis plan fixed before the main runs.

**TL;DR.** In a 2D multi-arm task, when all demonstrated arms pass their obstacle on the same side, with each arm's own demonstration distribution unchanged, the per-arm success of a centralized two-step regression policy (MIP) is higher than with independent sides by **17 percentage points** on average in four 2- and 4-arm setups, and by **23 and 27 points** in two 8-arm setups.
Flow matching (FM) led MIP in all 11 setups with independent demonstrations, yet with same-side demonstrations at 8 arms × 4 links and 800 or more demonstrations, MIP **failed far less often than FM** (about 1.5% against 12–14%, in all 12 seeds).
The practical point: a policy comparison on multi-robot data can change with how the robots' demonstrations are correlated, so report that correlation.

**[Read the technical report (PDF)](paper/narm_workshop/main.pdf)**

*Scope: a 2D simulation with one tuned setting per method. The focus on same-side demonstrations was chosen after seeing the results, and the original main question came out undetermined.*

![Per-arm success of FM and MIP with independent versus same-side demonstrations. MIP rises sharply in every configuration; FM starts near 0.95 in the 2- and 4-arm setups and rises less.](docs/assets/narm_sameside.png)

*Per-arm success of FM (circles) and MIP (squares). Hollow markers: independent demonstrations. Filled: same-side. `(N, k)` means N arms with k links each. Success is the area under the success-vs-log(dataset size) curve over 50 to 3200 demonstrations; bars are 95% t intervals over 12 seeds. The two 8-arm setups are a follow-up experiment.*

## The setup in 30 seconds

- **Task.** 1 to 8 planar arms must each pass a thin bar, above or below it, and reach their own goal. The arms never interact.
- **Policy.** One centralized network sees all arms and outputs all their actions, learned from scripted demonstrations.
- **Independent demonstrations.** Each arm's side is drawn on its own, half above and half below.
- **Same-side demonstrations.** All arms follow arm 1's side. Each single arm still goes above and below equally often, regardless of its goal.
- **Methods.** FM is flow matching with 20 integration steps. MIP (Minimal Iterative Policy, Pan et al.) is a regression policy that runs its network twice.

![Side-by-side MuJoCo animation of four planar arms rounding their bars: with independent sides two pass on one side and two on the other; with the same side all four pass on one side.](docs/assets/narm_mujoco.gif)

*Rendered in MuJoCo (simulation only; no physical robot was used), in real time: expert demonstrations for 4 arms with 4 links each, no trained policy. Each arm steers its tip around its own bar to its own goal, and the arms do not interact. The two demonstration sets share goals and start poses and differ only in the sides taken. [Higher-quality MP4](docs/assets/narm_mujoco.mp4).*

<table>
<tr>
<td width="50%"><img src="docs/assets/narm_scene.png" alt="A 4-link planar arm at its start pose, with two expert paths going above and below a bar to the goal."></td>
<td width="50%"><img src="docs/assets/narm_demos.gif" alt="Top-down schematic animation: with independent sides two arms pass above the bar and two below; with the same side all four pass above."></td>
</tr>
<tr>
<td><em>One arm in detail. Only the arm tip must avoid the bar; the links may cross it.</em></td>
<td><em>The same episode as a top-down schematic.</em></td>
</tr>
</table>

*The MuJoCo images are drawn by `scripts/narm_render_mujoco.py` and the schematics by `scripts/narm_fig_scene.py`. All of them use expert demonstrations only (no trained policy).*

## Key findings

### 1. Cross-arm agreement changes the policy comparison

| Per-arm success, AUC (independent → same-side) | FM | MIP |
|---|---|---|
| Mean of four 2- and 4-arm setups | 0.943 → 0.976 | 0.736 → 0.907 |
| 8 arms, 2 links each | 0.881 → 0.978 | 0.688 → 0.914 |
| 8 arms, 4 links each | 0.810 → 0.884 | 0.643 → 0.909 |

- MIP gained 14 to 20 points in each of the four 2- and 4-arm setups. A larger MIP, given FM's network width and training steps, gained about as much (+17 points on average).
- FM had little room left in the small setups (already 0.943), so how much its *advantage* shrinks depends on the scale used to measure it.
- A pre-specified secondary contrast, written down before the main runs, found FM's advantage over MIP 14 points smaller under same-side demonstrations.
- Of the six same-side setups, MIP finishes ahead of FM on this measure only at 8 arms × 4 links, which was not predicted. At 8 arms × 2 links FM stays ahead at every dataset size.
- Same-side demonstrations do not help every method: in one exploratory setup (4 arms, 4 seeds) an untuned diffusion policy got *worse* with them.

### 2. A one-arm-at-a-time MIP does not reach the same-side level

A follow-up trained MIP to see only one arm's observation and output only that arm's actions, with one network shared by all arms.
It was trained on each kind of demonstration and scored about the same on both (**0.72** on average). The centralized MIP scored 0.75 with independent demonstrations and **0.92** with same-side ones (2- and 4-arm setups, 200 and 800 demonstrations, 6 seeds).

So a model that leaves the other arms out, and with them any distraction they add, does not get to the same-side level.
The two models differ in several ways at once (input, output, loss, weight sharing, samples per step), so this does not isolate "seeing the other arms" as the reason.

### 3. At 8 arms × 4 links, FM's extra same-side failures are near-miss timeouts

A natural guess for FM's extra failures at 8 arms × 4 links: the arms disagree about which side to take. The recorded paths do not show that.
The first point below was tested with a rule written before the run; the rest are post hoc descriptions.

- In **2,434 failed episodes**, none had arms on opposite sides at replanning steps 16 or 24, before the bar.
- Failed arms were about half collisions (1,872) and half timeouts (1,894).
- Every timed-out arm had already passed the bar and narrowly missed the goal (median closest distance 0.0275, tolerance 0.02).
- Compared with independent demonstrations, same-side FM actually collided *less* (6.4% and 6.8% against 8.5% and 8.9%, at 800 and 3200 demonstrations). The extra failures are timeouts (5.7% and 6.8% against 0.1% and 0.2%).

Why those arms miss is not known.

### 4. Same-side MIP often has all arms on one side after its first pass

Post hoc description. MIP predicts an action chunk, then refines it with a second pass. Running each pass open loop from the start state shows how often all arms head to one side:

- **After the first pass**, same-side MIP: 50%, 66%, 78% of episodes at 2, 4 and 8 arms. Independent MIP: 15%, 3%, 0%.
- **The second pass** adds 18, 14 and 10 points for same-side MIP.

This describes the start state only, and it does not explain why MIP's success rises.

## What a rollout looks like

![Four evaluation episodes with four arms. All FM arms reach their goals; one or two MIP arms touch the bar in three of the four episodes.](docs/assets/narm_trajectories.png)

*An illustration, not a statistic: FM (top) and MIP (bottom) on 4 arms × 4 links, **independent** demonstrations, 800 demonstrations, one seed, the first 4 evaluation episodes (not hand-picked). × marks an arm touching the bar. Over all 300 episodes of this seed, per-arm success is 0.989 for FM and 0.693 for MIP.*

## Engineering and evaluation pitfalls learned

**1. Lower training loss, worse rollouts.** MIP at 3200 demonstrations was retrained with 4× the steps (96,000). Late training loss was lower in 11 of 11 setups; rollout success was lower in 8 of 11.
Relatedly, with independent demonstrations MIP did worse at 3200 demonstrations than at 800 in all 11 setups.
*Lesson: judge training length by closed-loop rollouts, not by the loss curve.*

![Learning curves for three configurations: FM levels off by 800 demonstrations, while MIP and the larger MIP-L drop from 800 to 3200.](docs/assets/narm_learning_curves.png)

*Three example setups, independent demonstrations. MIP-L is the larger MIP.*

**2. A two-group seed split at one setting went away at lower learning rates.** For the larger MIP on a single 32-link arm with 200 demonstrations, 12 seeds split into two groups: 8 at 0.36–0.59 success and 4 at 0.74–0.83.
At a learning rate of 3e-4 or 1e-4 instead of 1e-3, the split went away (the low seeds' mean rose from 0.43 to 0.68 and 0.76; the pre-written rule for "the low group is gone" still returns "cannot tell" overall).
The smaller MIP on the same cell moved differently: 0.787 at 1e-3, 0.824 at 3e-4, and down to **0.555 at 1e-4**.
*Lesson: tune the learning rate per setting before comparing models.*

**3. A bug in my own analysis, caught after the runs.** One experiment swapped in other arms' observations from "donor" episodes and split the donors by which side they were on.
The split used the side assigned when generating demonstrations, which the policy never observes.
It matched the side the arm actually took in **0.4994** of 48,580 arm-episodes: a coin flip, so the split could test nothing. The report states the correction.
*Lesson: before stratifying, check that the variable is related to what the model actually does.*

**4. Ceilings and operating points shape the metric.**

- FM was at 0.95 or higher in 5 of 11 setups, where its advantage cannot show any further growth.
- On a log-odds scale, the same-side change in FM's advantage even flips sign between setups (+0.40 in one, −1.09 in another).
- The amount of start-position noise was picked after seeing the sign of a single-arm pilot. In that small pilot (3 seeds, untuned settings), at higher noise levels FM's single-arm advantage turns negative for 2-link and 32-link arms.

*Lesson: leave headroom in the task, and report how the operating point was chosen.*

**5. Check that a decision rule can return every verdict.** Neither of the two pre-written rules about MIP's second pass could have returned "consistent with": at 8 arms the first pass left too little room. This was noticed only after the results.

## How the study was run

- The analysis plan was frozen in a git tag before the main runs (a local tag, not an external registry). The tag and commit history are in the private development repository; this public repository is a single snapshot commit.
- The original main question was whether FM's advantage depends on the number of arms when the total action dimension is fixed. It came out **undetermined**: the direction differs between action dimensions.
- The plan's secondary contrast was about FM's *advantage* under same-side demonstrations. The headline numbers, MIP's own success rising, are post hoc descriptions (the 8-arm ones from a later added experiment), and the focus on same-side demonstrations came after both results were seen.
- Seven additional experiments each had a prediction and reading rule committed before they ran. Not all predictions held.
- Many numbers above are post hoc descriptions; the report labels each one.
- Claude (Anthropic) was used to write the code, run the experiments and draft the report; the research question and the review of results were the author's.

## Honest limitations

1. **A 2D toy, in simulation only.** No physical robot was used. A thin bar, scripted demonstrations, arms that never interact, one centralized policy, at most 8 arms.
2. **One operating point.** A single start-position noise level, chosen with the sign of a pilot result in view.
3. **One setting per method.** Learning rate fixed at 1e-3 (varied at one cell only). FM also has the larger network, twice the training steps and 20 passes per action chunk against MIP's 2.
4. **Mechanism unexplained.** It is not known why MIP's success rises under same-side demonstrations.

## Repository structure

```text
dpm/                         planar-arm environment, policies (FM, MIP, DDPM, ...), data, provenance
scripts/                     experiment runners, analysis and figure scripts (this study: run_s2.py, analyze_narm.py, narm_*)
tests/                       pytest suite
results/narm/                result rows (JSONL) and generated reports
docs/
  ANALYSIS_PLAN_narm.md      analysis plan, frozen before the main runs
  narm/                      addenda for follow-up analyses
  experiments.tsv            run registry
  assets/                    figures used in this README
paper/narm_workshop/         technical report (main.tex, main.pdf)
```

## Quickstart

Python 3.12 and [uv](https://github.com/astral-sh/uv). A CPU environment is enough for tests and figures. Some tests compare against stored outputs recorded with the versions pinned below, so other versions may fail them.

```bash
git clone https://github.com/Jadiouo/multi-arm-fm-vs-mip && cd multi-arm-fm-vs-mip
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python numpy==2.5.4 scipy==1.18.1 mujoco==3.17.0 matplotlib pytest setuptools
uv pip install --python .venv/bin/python --no-build-isolation -e .
.venv/bin/pytest -q
```

**Redraw the main figure** from the stored results (no GPU, no training; writes a PDF and a JSON of the plotted values):

```bash
.venv/bin/python scripts/narm_v11_fig_sameside.py --pdf .scratch/narm_sameside.pdf
```

**Run one small experiment** (needs an NVIDIA GPU): 2 arms × 4 links, 200 demonstrations, one seed, FM and MIP with the main-run settings.
The recorded training and evaluation time for this cell was about 2.5 minutes of GPU time in total; yours will differ.

```bash
uv venv --python 3.12 .venv-gpu
uv pip install --python .venv-gpu/bin/python torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv-gpu/bin/python numpy==2.5.4 scipy==1.18.1 mujoco==3.17.0 matplotlib pytest setuptools
uv pip install --python .venv-gpu/bin/python --no-build-isolation -e .

.venv-gpu/bin/python scripts/run_s2.py --tag quickstart --out .scratch/quickstart \
  --coupling C0 --configs 2x4 --n_demos 200 --seeds 1 --device cuda \
  --methods FlowMatching,MIP \
  --method_cfg FlowMatching:act_norm=zscore,width=1024,steps=48000 \
  --method_cfg MIP:act_norm=minmax,width=512,steps=24000 \
  --train_base 170000 --eval_base 170500 --lr 1e-3 --eval_eps 300 \
  --T 60 --bar_half 0.16 --rho_train 0.017 --rho_eval 0.017
```

`--coupling C0` is independent demonstrations; `C1` is same-side.
Results are appended to `.scratch/quickstart/quickstart.jsonl` (field `norm_success`); finished cells are skipped on rerun.
The published rows for this cell and seed read 0.990 (FM) and 0.692 (MIP); other hardware or library versions may not match exactly.

## More

- [Technical report](paper/narm_workshop/main.pdf)
- [Analysis plan](docs/ANALYSIS_PLAN_narm.md) (in Traditional Chinese). Some documents refer to working notes and commits of the private development repository, which are not published.
- [Development notes for the earlier stages](docs/dev_notes_s0_s1.md)

## License

MIT; see [LICENSE](LICENSE). The MIP loss and sampler in `dpm/policies.py` follow the official MIT-licensed implementation (`simchowitzlabpublic/much-ado-about-noising`), as noted in that file.
