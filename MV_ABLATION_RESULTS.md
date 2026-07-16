# Released-checkpoint MV audit

This branch is based directly on upstream commit
[`3a456f7`](https://github.com/keio-smilab26/ReMoRa/commit/3a456f7a1e6fde166e9355478a33f41bad24e589).
It adds only:

1. an opt-in fix that stages raw GOP motion vectors in the fields consumed by
   `llava_arch.py`; and
2. two evaluation-only causal interventions: zero the MV input to RMR, or zero
   the complete RMR output before GOP fusion.

The released [`naisekizero/ReMoRa`](https://huggingface.co/naisekizero/ReMoRa)
checkpoint was evaluated on the complete five-dataset suite. All arms used the
same checkpoint, examples, GOP loader, prompts, decoding settings, and scoring.
Only the switches shown below changed.

## Interventions

| Arm | Arguments | Meaning |
|---|---|---|
| Baseline | `--no-raw_mv_staging_fix --mv_variant original` | Upstream evaluation behavior |
| Fix + real MV | `--raw_mv_staging_fix --mv_variant original` | Stage raw MVs for the released RMR path |
| Fix + zero MV | `--raw_mv_staging_fix --mv_variant zero_mv` | Evaluate `RMR(0) + 0` through its residual path |
| Fix + zero RMR | `--raw_mv_staging_fix --mv_variant zero_rmr` | Set the complete RMR output to zero before GOP fusion |

The `zero_mv` and `zero_rmr` arms require both GOP loading and the staging fix.
Defaults preserve upstream behavior.

## Full evaluation

Values are accuracy percentages. Parentheses are percentage-point differences
from the unpatched baseline.

| Dataset | Paper | Baseline: no fix | Fix + real MV | Fix + zero MV | Fix + zero RMR |
|---|---:|---:|---:|---:|---:|
| LongVideoBench | 60.8 | 58.19 | 58.04 (-0.15) | 57.89 (-0.30) | 58.04 (-0.15) |
| MLVU | 72.1 | 69.78 | 69.60 (-0.18) | 69.50 (-0.28) | 69.60 (-0.18) |
| NExT-QA | 84.2 | 82.38 | 82.39 (+0.01) | 82.37 (-0.01) | 82.43 (+0.05) |
| PerceptionTest | 67.7 | 66.91 | 67.16 (+0.25) | 67.24 (+0.32) | 67.32 (+0.41) |
| Video-MME | 64.4 | 62.96 | 62.67 (-0.30) | 62.70 (-0.26) | 62.52 (-0.44) |
| **Macro average** | **69.84** | **68.04** | **67.97 (-0.07)** | **67.94 (-0.10)** | **67.98 (-0.06)** |

The full split contains 33,915 questions: 1,337 LongVideoBench, 2,174 MLVU,
8,564 NExT-QA, 19,140 PerceptionTest, and 2,700 Video-MME.

## Paired comparisons against fixed real MV

Video-clustered bootstrap confidence intervals account for multiple questions
from the same video. Exact McNemar tests use paired question-level correctness.

| Intervention | Macro delta (pp) | 95% clustered CI | Changed predictions | Wrong to right | Right to wrong | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| Zero MV | -0.031 | [-0.182, +0.120] | 383 / 33,915 (1.13%) | 161 | 152 | .651 |
| Zero RMR | +0.009 | [-0.151, +0.170] | 417 / 33,915 (1.23%) | 183 | 154 | .127 |

The staging fix itself changes macro accuracy by -0.074 percentage points
relative to the upstream behavior (95% video-clustered CI: [-0.372, +0.219]).

No aggregate or per-dataset comparison between real MV and either causal
intervention is statistically distinguishable from zero. On this released
checkpoint and evaluation setup, real MV/RMR signal therefore does not produce
a measurable accuracy benefit. This result concerns the released checkpoint;
it does not by itself establish what motion information was used during
training or what a differently trained checkpoint could learn.

## Scope of the patch

The existing magnitude calculation and GOP reduction remain unchanged:

```python
mags = (mv[..., 0] ** 2 + mv[..., 1] ** 2).sqrt()
```

The fix additionally stages the raw two-channel MV sequence, I-frame indices,
and GOP boundaries in the fields already consumed by `llava_arch.py`. No model
weights, dataset-specific scoring logic, prompts, or decoding parameters are
changed.
