import sys


MESSAGE = (
    "scripts/run_pipeline.py is deprecated and disabled. "
    "Use: python scripts/run_experiment.py --config <config.yaml>\n"
)


if __name__ == "__main__":
    sys.stderr.write(MESSAGE)
    raise SystemExit(2)
