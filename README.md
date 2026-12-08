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
