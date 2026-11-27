"""Run Model 4 — All Seen cumulative-data reference with fresh model per stage."""
import argparse
from training.incremental import ExperimentSettings, add_standard_cli, override_settings, run_experiment

SEED = 42
EPOCHS_INITIAL = 50
EPOCHS_INCREMENTAL = 30
BATCH_SIZE = 64
BACKBONE_LR = 0.001
CLASSIFIER_LR = 0.01


def main():
    parser = add_standard_cli(argparse.ArgumentParser(description="GTSRB Model 4: All Seen"))
    args = parser.parse_args()
    settings = ExperimentSettings(method="all_seen",seed=SEED,epochs_initial=EPOCHS_INITIAL,
        epochs_incremental=EPOCHS_INCREMENTAL,batch_size=BATCH_SIZE,backbone_lr=BACKBONE_LR,
        classifier_lr=CLASSIFIER_LR)
    run_experiment(override_settings(settings,args))


if __name__ == "__main__":
    main()
