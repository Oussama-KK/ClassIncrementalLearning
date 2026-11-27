"""Run Model 3 — Rehearsal + Knowledge Distillation."""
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
KD_TEMPERATURE = 2.0
KD_WEIGHT = 1.0


def main():
    parser = add_standard_cli(argparse.ArgumentParser(description="GTSRB Model 3: Rehearsal + KD"))
    parser.add_argument("--memory-capacity",type=int,default=MEMORY_CAPACITY)
    parser.add_argument("--replay-fraction",type=float,default=REPLAY_FRACTION)
    parser.add_argument("--kd-temperature",type=float,default=KD_TEMPERATURE)
    parser.add_argument("--kd-weight",type=float,default=KD_WEIGHT)
    args = parser.parse_args()
    settings = ExperimentSettings(method="rehearsal_kd",seed=SEED,epochs_initial=EPOCHS_INITIAL,
        epochs_incremental=EPOCHS_INCREMENTAL,batch_size=BATCH_SIZE,backbone_lr=BACKBONE_LR,
        classifier_lr=CLASSIFIER_LR,memory_capacity=args.memory_capacity,
        replay_fraction=args.replay_fraction,kd_temperature=args.kd_temperature,kd_weight=args.kd_weight)
    run_experiment(override_settings(settings,args))


if __name__ == "__main__":
    main()
