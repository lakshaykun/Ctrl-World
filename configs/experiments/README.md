# Experiment specifications

Use method_dataset_split names. Record only portable settings and input identifiers, never credentials, absolute machine paths or generated results. These are specifications, not an automatic config loader. Pass supported options to each CLI explicitly; see [run conventions](../../docs/EXPERIMENTS.md).

See [the CPU pairwise example](pairwise_droid_pilot.json). Use one JSON object with experiment, dataset, architecture, module, integer seed and an options object keyed by real CLI flags. The seed is metadata, not automatically injected. Keep output paths run-specific. Include input revisions or content digests in the run record.
