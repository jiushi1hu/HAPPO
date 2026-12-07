# Five-reservoir HAPPO

The cascade operates WDD, BHT, XLD, XJB and THR daily. Each actor uses 22 local, neighbor and system features. The centralized critic uses the concatenated 110 features. The physical model, issued inflow forecasts, observations, action bins, system reward, GAE and value normalization follow the MAPPO baseline. Daily operating bounds and seasonal level ramps constrain dispatch. Local reward uses installed-capacity-normalized power minus relative ecological-flow and guaranteed-output deficits, plus the signed action-correction penalty. Global reward uses normalized system power minus the sum of relative navigation-flow deficits. Agents weight local and global rewards equally. The paper configuration uses five independently parameterized scalar critics. All five see the same 110-dimensional centralized state. Each fits its own reservoir's mixed return and supplies that actor's GAE baseline. The paper reports the replicated module budget but does not disclose the per-critic loss targets. This implementation uses MAPPO’s per-reservoir reward-channel convention. ValueNorm tracks the five channels separately and updates once per rollout. Advantages enter PPO without standardization. The optional global and shared_v_per_a modes retain a single scalar system-return critic.

Five independent actors and Adam optimizers train sequentially on a frozen rollout, in a seeded random order per update. Each actor's clipped policy surrogate is multiplied by the product of the already updated actors' final-to-collection likelihood ratios. Inactive rows contribute a unit ratio. A collapsed physical release interval still permits a command-dependent penalty and remains active. Entropy retains the same active-mask weighting as the baseline. The critic trains after all five actors. Each optimizer takes 60 steps per collection round (10 epochs of six minibatches of 1,825 joint transitions). All five actors reuse each epoch’s transition order. Their stored likelihoods, advantages and cumulative factors follow the same minibatch indices.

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

## Diagnostics

The daily trajectory CSV links hydrology and rewards with frozen critic predictions, TD residuals, raw and normalized advantages, and the sequential likelihood factor for each actor. Inference checkpoints contain five actor state dictionaries, the centralized critic, value-normalization state and source/data/config provenance. Replay checks model, data, effective settings and inference-source provenance. Historical checkpoints with different physical inputs require their original data directory. The earlier counterfactual and correctness-report utilities are outside the aligned training path.

Use `python -B examples/train_cascade.py --help` for CLI options and `python -B -m unittest discover -s tests` for regression tests, including an independent check of the accumulated HAPPO likelihood factors.
