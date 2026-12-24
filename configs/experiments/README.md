# Managed specifications

Use [pairwise_droid_pilot.json](pairwise_droid_pilot.json) as the CPU template. The [shared parser](../experiment.py) validates actual CLI flags and generates a stable argv. For contextual training select training.train_contextual_set_scorer, SetScorer, contextual_set_pairs.npz and best_contextual_set_scorer.pt. Review its distinct defaults before setting overrides. Never store credentials or machine-specific paths here. See the [full run procedure](../../docs/EXPERIMENTS.md).

The [PHHS follow-up](phhs_followup.json) uses the manual history batch runner. Preview it with `python3 -m scripts.experiments.history_batch --phhs-followup`. See the [protocol and resource limits](../../docs/history_selection/02_phhs_followup.md). Omit the flag to preview the original history selection plan.

Preview the [anchor study](history_anchors.json) with `python3 -m scripts.experiments.history_batch --anchor-study`. It inherits the pinned PHHS fit and adds a matched comparison of initial and current slots. See the [study protocol](../../docs/history_selection/03_history_anchors.md).
