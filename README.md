# Five-reservoir HAPPO

The cascade operates WDD, BHT, XLD, XJB and THR daily. Each actor uses 22 local, neighbor and system features. The centralized critic uses the concatenated 110 features. The engineering action mapping and the two lagged action coordinates are described below. The issued inflow forecasts, action bins, system reward, GAE and value normalization follow the MAPPO baseline. Daily operating bounds and seasonal level ramps constrain dispatch. Local reward uses installed-capacity-normalized power minus relative ecological-flow and guaranteed-output deficits, plus the signed action-correction penalty. Global reward uses normalized system power minus the sum of relative navigation-flow deficits. Agents weight local and global rewards equally. The paper configuration uses five independently parameterized scalar critics. All five see the same 110-dimensional centralized state. Each fits its own reservoir's mixed return and supplies that actor's GAE baseline. The paper reports the replicated module budget but does not disclose the per-critic loss targets. This implementation uses MAPPO’s per-reservoir reward-channel convention. The default HARL backend tracks the five ValueNorm channels separately and updates once per rollout. Advantages enter PPO without standardization. The optional global and shared_v_per_a modes retain a single scalar system-return critic.

In HARL, five independent actors and Adam optimizers train sequentially on a frozen rollout, in a seeded random order per update. Each actor's clipped policy surrogate is multiplied by the product of the already updated actors' final-to-collection likelihood ratios. Inactive rows contribute a unit ratio. A collapsed physical release interval still permits a command-dependent penalty and remains active. Entropy retains the same active-mask weighting as the baseline. The critic trains after all five actors. Each optimizer takes 60 steps per collection round (10 epochs of six minibatches of 1,825 joint transitions). All five actors reuse each epoch’s transition order. Their stored likelihoods, advantages and cumulative factors follow the same minibatch indices.

Appendix A.3 and Table A.3 of Xie et al. specify a 5Res budget of 1,244,025. Each Actor has 134,308 trainable parameters and each centralized Critic has 114,497. Five pairs use 671,540 policy and 572,485 value parameters. All hidden widths are [64, 128, 256, 256], with orthogonal initialization, ReLU, no recurrence, and no input or hidden LayerNorm. Each critic optimizes its own mean loss and receives its own gradient-norm cap. A single Adam call steps all five disjoint parameter sets on each minibatch. Previous checkpoint revisions require the source tree that wrote them.

## Run the five-reservoir comparison

From HAPPO, using an interpreter with Torch, Gym, PyYAML, NumPy and Matplotlib:

```sh
run_dir="runs/happo_5res_paper_$(date +%Y%m%d_%H%M%S)"
python -B examples/train_cascade.py --algorithm happo --critic_mode per_reservoir \
  --seeds 10 20 30 40 50 --episodes 300 --episode-days 1825 --parallel-envs 6 \
  --gamma 0.995 --gae-lambda 0.95 --ppo-epochs 10 --advantage-normalization none \
  --hidden-layer-norm false --observation-normalization bounded --action-distribution categorical \
  --action-bins 100 --diagnostics --trajectory-diagnostics --save-checkpoints \
  --episode-log "$run_dir/training.jsonl" --plot-output "$run_dir/curves"
```

Appendix A.4 fixes the seeds, 50 rounds and interaction budget. The authors' public optimizer configuration specifies ValueNorm on, advantage normalization off, entropy weight 0.016, value weight 0.6 and gradient norm cap 10. The command uses bounded observation encoding to match the latest local MAPPO experiment. The YAML also supports MAPPO’s original encoding, which is its default. The paper does not fully specify the inflow transform, training-window schedule, or local calendar. The comparison uses MAPPO's training-only fitted references, same coverage-balanced sampler, annual inputs and February 29 filtering. Both evaluate the 2020–2024 validation sequence each round and the final policy on 1998, 1999, 1970, 1997 and 2006 in order.

Both local repositories use guaranteed output thresholds [1200, 3000, 3500, 2000, 4400] MW and THR ecological flow 5700 m³/s. Table A.1 specifies [2290, 4567.5, 5345.7, 2750, 4990] MW and 6000 m³/s. The shared local dataset defines this comparison. Absolute dispatch and violation rates are specific to these inputs. For a paired MAPPO run, explicitly match the seeds, normalization flags and evaluation protocol. A scalar MAPPO critic in shared_v_per_a mode gives the published aligned MAPPO parameter budget of 248,805. Its system-return target differs from HAPPO’s five mixed-return targets. MAPPO per_reservoir instead matches the five target definitions and has a 5-output centralized network, which changes its parameter budget.

## Select the HAPPO training backend

Run from the project root. HARL is the default and requires only the base installation. For the DI-engine comparison install the optional dependency in an isolated environment with the same Python and Torch versions used for HARL.

```sh
python -m pip install -e '.[di_engine]'
python -c "from importlib.metadata import version; print(version('DI-engine'))"
```

Run the following commands in the same shell with fresh output directories. Both select the same independently constructed data, bounded 22-feature encoding, 100 categorical bins, reservoir-specific mixed rewards, seed set, 50-update budget and evaluator. The timestamp prevents separate comparisons from reusing output files.

```sh
stamp=$(date +%Y%m%d_%H%M%S)
python -B examples/train_cascade.py --training-backend harl \
  --critic_mode per_reservoir --observation-normalization bounded --hidden-layer-norm false \
  --seeds 10 20 30 40 50 --episodes 300 --parallel-envs 6 --episode-days 1825 \
  --episode-log "runs/harl_${stamp}/training.jsonl" --save-checkpoints --no-plot

python -B examples/train_cascade.py --training-backend di_engine \
  --critic_mode per_reservoir --observation-normalization bounded --hidden-layer-norm false \
  --seeds 10 20 30 40 50 --episodes 300 --parallel-envs 6 --episode-days 1825 \
  --episode-log "runs/di_engine_${stamp}/training.jsonl" --save-checkpoints --no-plot
```

DI-engine **0.5.3** supplies the native discrete HAPPO learner. Both backends use the same initialized actor and critic networks (1,244,025 trainable parameters). DI-engine's second initialization pass is disabled to preserve these weights. The shared collector stores the sampled command and each reservoir's mixed reward. The adapter orders complete trajectories by collector lane before handing samples to DI-engine. Each agent sees its own 22 inputs and the same 110-feature centralized state. Each real episode end stops the GAE trace.

DI-engine updates agents in hydraulic order, recomputes GAE from its current critic each epoch, scales values by its shared running return standard deviation, uses native clipped value loss and steps both optimizers per minibatch. The regular collector's frozen-return summaries are for reporting only in this mode. The run configuration records the effective native learner settings separately from the common input configuration. Periodic validation, final held-out evaluation, dispatch logs and inference checkpoints use the existing repository paths. The HARL-specific optimizer and frozen-advantage trajectory diagnostics apply only to HARL.

The public configuration specifies 10 epochs, batch size 1,825, actor/critic learning rates 0.0005, discount 0.995, GAE lambda 0.95, PPO clip 0.2, value weight 0.6, entropy weight 0.016, gradient norm cap 10, value normalization enabled and advantage normalization disabled. The authors did not release their executable reservoir learner or pin its DI-engine version. The version choice and use of its native defaults are reproduction assumptions. [Published configuration](https://github.com/lovemevol/Multi-Agent-Paper/blob/afa537c4fd92ba5b1a2a3602e2bc0d709dc9355e/configs/main_comparison.yaml#L23-L38) · [Reproduction audit](REPRODUCTION_AUDIT.md)

## Diagnostics

The daily trajectory CSV links hydrology and rewards with frozen critic predictions, TD residuals, raw and normalized advantages, and the sequential likelihood factor for each actor. Inference checkpoints contain five actor state dictionaries, the centralized critic, value-normalization state and source/data/config provenance. Replay checks model, data, effective settings and inference-source provenance. Historical checkpoints with different physical inputs require their original data directory. The earlier counterfactual and correctness-report utilities are outside the aligned training path.

Use `python -B examples/train_cascade.py --help` for CLI options and `python -B -m unittest discover -s tests` for regression tests, including an independent check of the accumulated HAPPO likelihood factors.

### Optional two-stage release constraints

Add `--action-constraint-mode two_stage` to the existing HAPPO command for either backend. The default `engineering` maps bin k to k/99 times the total engineering outlet capacity, then projects onto the cascade-compatible next-storage interval. The lower engineering bound is zero. The default leaves services soft. This interpretation of Eqs. (3)–(4) is a reproduction hypothesis. In both modes observation entries 8 and 14 carry the previous proposed and executed normalized actions directly. Both modes use the configured cascade propagation, operating limits, daily level limits and ramp settings.

For each reservoir, let $I$ be incremental inflow plus today's executed upstream release. Let $S$ be current storage and $[S_{lo},S_{hi}]$ the permitted end storage. The Eq. (3) interval intersects $[I+(S-S_{hi})/\Delta t, I+(S-S_{lo})/\Delta t]$ with nonnegative release, outlet capacity and the backward-propagated downstream compatibility envelope to obtain the hard mapping bounds $[L,U]$. A command $a$ gives $q_t=L+a(U-L)$.

Two-stage mode requires backward cascade compatibility. Eq. (4) retains releases within $[L,U]$ satisfying both flow floors and the guaranteed output. With $c(q)=\rho g\eta H(q)/10^6$ in MW per m³/s, modeled turbine flow is $\min(q,Q_{turb,max},P_{installed}/c(q))$. Fixed head gives a constant coefficient. The storage-sensitivity model evaluates mean forebay level using the candidate end storage. The solver checks each stage-storage interpolation segment, including upper bounds caused by reduced head at high release. Projection selects the closest feasible release, breaking an exact tie toward the smaller release. These conditions are local to the reservoir given the executed upstream flow.

If the service intersection is empty, the hard-feasible target is executed. Individual feasibility flags describe what each requirement could achieve on the physical interval. Deficits measure what the executed release and modeled output actually achieved. For positive Eq. (3) mapping width, the executed action is $(q_e-L)/(U-L)$. A zero-width mapping interval maps every command to the same release, so the recorded inverse equals the requested command and the correction is zero. The existing 0.03 tolerance and reward calculation apply.

Each seed's `*_steps.csv` records both stages for every training, periodic evaluation and final evaluation decision. The per-reservoir `service_intervals_m3s` column is a JSON array of closed intervals, with `[]` for an empty intersection. The daily correction CSV also records the complete service intersection. Both CSVs include separate mapping, hard physical and service bounds. Service extrema are blank for an empty intersection and span the outer endpoints for a disconnected intersection. Mapping bounds equal hard physical bounds by construction. Service bounds can coincide with them, narrow them, or be empty. Each row also records the command, target, execution, normalized correction, penalty, feasibility flags and three service deficits. Files use the episode-log stem, the plot-output stem if provided alone, or `two_stage_seed<seed>_steps.csv` in the working directory.
