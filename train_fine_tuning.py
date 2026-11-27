"""Run Model 1 — Fine-Tuning. Edit values below or pass command-line overrides."""
import argparse
from training.incremental import ExperimentSettings, add_standard_cli, override_settings, run_experiment

# Model-specific settings live here. No YAML/configs directory is needed.
SEED = 42
EPOCHS_INITIAL = 50
EPOCHS_INCREMENTAL = 30
BATCH_SIZE = 64
BACKBONE_LR = 0.001
CLASSIFIER_LR = 0.01


def main():
    parser = add_standard_cli(argparse.ArgumentParser(description="GTSRB Model 1: Fine-Tuning"))
    args = parser.parse_args()
    settings = ExperimentSettings(method="fine_tuning", seed=SEED, epochs_initial=EPOCHS_INITIAL,
        epochs_incremental=EPOCHS_INCREMENTAL, batch_size=BATCH_SIZE, backbone_lr=BACKBONE_LR,
        classifier_lr=CLASSIFIER_LR, memory_capacity=0)
    run_experiment(override_settings(settings,args))


if __name__ == "__main__":
    main()
