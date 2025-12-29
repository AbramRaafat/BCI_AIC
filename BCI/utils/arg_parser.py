"""_summary_"""

import argparse
from typing import Literal, Tuple

from BCI.configs import ssvep_config

class CLIArgs(argparse.Namespace):
    """
    Typed namespace for command-line arguments.
    Enables static analysis and auto-completion.
    """
    # Experiment Params
    exp_name: str
    task: Literal["MI", "SSVEP"]
    device: Literal["cpu", "gpu"]
    results_dir: str
    seed: int
    
    # Data and Preprocessing Params
    data_path: str
    baseline_correction: bool
    amplitude_scaling: bool
    normalization: bool
    robust_detrend: bool

    # Model Training Params
    batch_size: int
    epochs: int
    lr: float
    weight_decay: float
    resume: bool
    cp_path: str

    # Augmentation Params
    aug_multiplier: int
    aug_noise: float
    aug_scale_range: Tuple[float, float]
    
    # Evaluation Params
    test: bool


def create_parser() -> CLIArgs:
    """
    Creates and configures the argument parser for the BCI project.
    """
    parser = argparse.ArgumentParser(
        prog="Brain Computer Interface",
        description="A modular pipeline to train and evaluate DL models for EEG classification.",
        epilog="This project supports SSVEP and can be extended for other tasks like MI.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        add_help=True,
    )

    # --- Experiment Params ---
    exp_group = parser.add_argument_group('Experiment Parameters')
    exp_group.add_argument("--exp_name", type=str, default="ssvep_csdudofn_run", help="A name for the experiment, used for saving artifacts.")
    exp_group.add_argument("--task", type=str, default="SSVEP", help="Task type.", choices=["MI", "SSVEP"])
    exp_group.add_argument("--device", default="gpu", type=str, help="Device to run the model on.", choices=["cpu", "gpu"])
    exp_group.add_argument("--results_dir", type=str, default="results/", help="Directory to save checkpoints and predictions.")
    exp_group.add_argument("--seed", type=int, default=ssvep_config.SEED, help="Random seed for reproducibility.")

    # --- Data and Preprocessing Params ---
    data_group = parser.add_argument_group('Data and Preprocessing')
    data_group.add_argument("--data_path", type=str, default=ssvep_config.DEFAULT_BASE_PATH, help="Path to the root dataset directory.")
    data_group.add_argument('--no_baseline_correction', action='store_false', dest='baseline_correction', help='Disable trial-mean baseline correction.')
    data_group.add_argument('--no_amplitude_scaling', action='store_false', dest='amplitude_scaling', help='Disable amplitude scaling by the divisor.')
    data_group.add_argument('--apply_normalization', action='store_true', dest='normalization', help='Enable Z-score normalization (off by default).')
    data_group.add_argument('--no_robust_detrend', action='store_false', dest='robust_detrend', help='Disable robust detrending.')

    # --- Model Training Params ---
    train_group = parser.add_argument_group('Training Parameters')
    train_group.add_argument("--batch_size", type=int, default=ssvep_config.BATCH_SIZE, help="Batch size for training and evaluation.")
    train_group.add_argument("--epochs", type=int, default=ssvep_config.EPOCHS, help="Number of training epochs.")
    train_group.add_argument("--lr", type=float, default=ssvep_config.LEARNING_RATE, help="Learning rate for the Adam optimizer.")
    train_group.add_argument("--weight_decay", type=float, default=ssvep_config.WEIGHT_DECAY_CONFIG, help="Weight decay (L2 penalty) for the optimizer.")
    train_group.add_argument("--resume", action="store_true", help="Continue training from a specified checkpoint.")
    train_group.add_argument("--cp_path", type=str, default=None, help="Path to the checkpoint file to resume from.")

    # --- Augmentation Params ---
    aug_group = parser.add_argument_group('Augmentation Parameters')
    aug_group.add_argument('--aug_multiplier', type=int, default=ssvep_config.AUGMENTATION_MULTIPLIER_CONFIG, help='Factor to multiply training data by.')
    aug_group.add_argument('--aug_noise', type=float, default=ssvep_config.AUG_NOISE_FACTOR_CONFIG, help='Noise factor for augmentation.')

    # --- Evaluation Params ---
    eval_group = parser.add_argument_group('Evaluation Parameters')
    eval_group.add_argument("--test", action="store_true", help="Enable test mode to evaluate on the test set and generate a submission file.")

    # Set default boolean values from the config file
    parser.set_defaults(
        baseline_correction=ssvep_config.APPLY_BASELINE_CORRECTION_CONFIG,
        amplitude_scaling=ssvep_config.APPLY_AMPLITUDE_SCALING_CONFIG,
        normalization=ssvep_config.APPLY_NORMALIZATION_CONFIG,
        robust_detrend=ssvep_config.APPLY_ROBUST_DETREND_CONFIG,
        resume=False,
        test=False
    )
    
    return parser.parse_args(namespace=CLIArgs())

if __name__ == "__main__":
    args = create_parser()
    print("Parsed Arguments:")
    print(args)
