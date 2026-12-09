# Forgetting in Order: Dual-Objective Curriculum Learning for LLM Unlearning

**Curriculum Unlearning (CUL)** orders and schedules forget samples using a method-specific forgetting signal and a retain-interference signal.

![CUL framework](assets/overview.png)

## Core implementation

- `cul/scoring.py`: rank normalization and gated dual-objective priority scoring.
- `cul/scheduling.py`: expanding-window, exposure-aware sampling.

The implementation accepts precomputed signals and caller-supplied settings.

## Installation

```bash
pip install -r requirements.txt
```

Additional code and resources will be added over time.

## Limitations and Future Work

Nevertheless, our findings remain primarily empirical: CUL relies on static scores computed at $\theta_0$ and short empirical probes without a unified theoretical characterization of optimal forgetting orders. Moreover, although CUL reduces average variance, unlearning trajectories can still exhibit noticeable sensitivity to random order seeds and specific model or benchmark settings; extending CUL to dynamic re-scoring and larger-scale models remains future work.
