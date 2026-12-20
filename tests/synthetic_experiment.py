"""Tiny CPU-only integration probe; no torch, model training or real datasets."""
import random
from configs.experiment import PROBE, parser
from scripts.experiment_runtime import checkpoint_saved, observe, write_new


def main():
    args = parser(PROBE, __doc__).parse_args()
    random.seed(args.seed)
    observe(args, "SeedProbe", {"python": args.seed}, device="cpu", evaluation="synthetic")
    payload = args.pairs.read_bytes() + random.randbytes(8)
    with (args.output_dir / "sample.bin").open("xb") as file:
        file.write(payload)
    checkpoint_saved(0)
    write_new(args.output_dir / "metrics.json", {"length": len(payload)})


if __name__ == "__main__":
    main()
