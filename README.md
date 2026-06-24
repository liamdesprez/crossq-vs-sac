# CrossQ vs SAC (PyTorch)

A minimal PyTorch implementation of **CrossQ** ([Bhatt et al., ICLR 2024](https://openreview.net/forum?id=PczQtTsTIX))
alongside a faithful SAC baseline (following [denisyarats/pytorch_sac](https://github.com/denisyarats/pytorch_sac)),
so the two can be compared on Gymnasium MuJoCo tasks with identical plumbing.

CrossQ removes SAC's target networks entirely and instead stabilizes TD
learning by putting batch normalization in the critic and running a single
joint forward pass over the concatenated `(s, a)` and `(s', a')` batches, so
the normalization statistics cover both distributions. The critic is widened
to 2048 units, Adam's beta1 is lowered to 0.5, and the policy is updated every
3 critic updates. UTD stays at 1.

## Results

### HalfCheetah-v4

![HalfCheetah-v4 results](results/HalfCheetah-v4_results.png)

Solid line: IQM (Interquartile Mean) across 4 seeds.
Shaded area: 70% quantile interval (15th–85th percentiles).

## Files

```
common.py        shared pieces: actor, replay buffer, env helpers
sac.py           SAC agent (target networks, clipped double-Q)
crossq.py        CrossQ agent (no target nets, cross-batch BN critic)
train.py         training/eval loop for both, logs to wandb
plot_results.py  download wandb data and plot IQM learning curves
```

## Notes on paper fidelity

- Hyperparameters follow Table 1 of the paper: lr 1e-3, batch 256, discount
  0.99, critic 2048×2048, actor 256×256, Adam betas (0.5, 0.999), policy
  delay 3, no target networks.
- The critic uses plain `BatchNorm1d` (momentum 0.01 in PyTorch convention,
  i.e. the paper's 0.99).
- During the actor update the critic's norm layers run in eval mode, so
  running statistics are only ever updated by the cross-batch critic pass.
- One deliberate simplification: the reference implementation also applies
  batch normalization inside the policy network; here the actor is a
  plain MLP shared with the SAC baseline.
