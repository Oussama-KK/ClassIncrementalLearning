"""Run Model 2 — Rehearsal. Edit values below or pass command-line overrides."""
import argparse
from training.incremental import ExperimentSettings, add_standard_cli, override_settings, run_experiment

SEED = 42
EPOCHS_INITIAL = 50
EPOCHS_INCREMENTAL = 30
BATCH_SIZE = 64
BACKBONE_LR = 0.001
CLASSIFIER_LR = 0.01
MEMORY_CAPACITY = 430
REPLAY_FRACTION = 0.5


def main():
    parser = add_standard_cli(argparse.ArgumentParser(description="GTSRB Model 2: Rehearsal"))
    parser.add_argument("--memory-capacity",type=int,default=MEMORY_CAPACITY)
    parser.add_argument("--replay-fraction",type=float,default=REPLAY_FRACTION)
    args = parser.parse_args()
    settings = ExperimentSettings(method="rehearsal", seed=SEED, epochs_initial=EPOCHS_INITIAL,
        epochs_incremental=EPOCHS_INCREMENTAL, batch_size=BATCH_SIZE, backbone_lr=BACKBONE_LR,
        classifier_lr=CLASSIFIER_LR,memory_capacity=args.memory_capacity,
        replay_fraction=args.replay_fraction)
    run_experiment(override_settings(settings,args))


if __name__ == "__main__":
    main()
