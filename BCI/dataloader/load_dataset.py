"""
Data loading module for the EEG dataset.

Provides a high-level function `load_data` to load EEG data
for a specific task (MI or SSVEP) and mode (train or test).
"""

import os
import pandas as pd
import numpy as np
from utils.arg_parser import CLIArgs


def _load_single_split(mode, task, metadata_df, base_path):
    """
    Internal helper function to load all EEG trials for a single split.
    (e.g., all 'train' data for 'MI' task).

    Args:
        mode (str): The dataset split to load. One of 'train', 'validation', 'test'.
        task (str): The task to load. One of 'MI', 'SSVEP'.
        metadata_df (pd.DataFrame): The metadata for the specified mode.
        base_path (str): The root directory of the dataset.

    Returns:
        tuple: A tuple containing (X, y):
               - X (np.ndarray): Shape (n_instances, n_timesteps, n_channels)
               - y (np.ndarray): Shape (n_instances,). Empty for 'test' mode.
    """
    print(f"--> Loading split: mode='{mode}', task='{task}'")

    if task == "MI":
        samples_per_trial = 2250  # 9 seconds * 250 Hz
    else:  # SSVEP
        samples_per_trial = 1750  # 7 seconds * 250 Hz

    all_trials_data = []
    all_labels = []

    # Group by the elements that define a unique file path: subject and session.
    grouped = metadata_df.groupby(["subject_id", "trial_session"])

    for (subject, session), group_df in grouped:
        # Construct the path to the single EEGdata.csv for this group.
        # This path is unique for the given (task, mode, subject, session).
        eeg_path = os.path.join(
            base_path, task, mode, subject, str(session), "EEGdata.csv"
        )

        try:
            eeg_session_data = pd.read_csv(eeg_path)
        except FileNotFoundError:
            print(
                f"\t[Warning] File not found: {eeg_path}. Skipping {len(group_df)} trials."
            )
            continue

        # Iterate through each trial described in the metadata for this specific file
        for _, row in group_df.iterrows():
            trial_num = int(row["trial"])
            start_idx = (trial_num - 1) * samples_per_trial

            trial_data = eeg_session_data.iloc[
                start_idx : start_idx + samples_per_trial
            ]

            if trial_data.shape[0] == samples_per_trial:
                all_trials_data.append(trial_data.values)
                if "label" in row:
                    all_labels.append(row["label"])
            else:
                print(
                    f"\t[Warning] Trial {trial_num} in {eeg_path} has incorrect shape. "
                    f"Expected {samples_per_trial}, got {trial_data.shape[0]}. Skipping."
                )

    X = np.array(all_trials_data)
    y = np.array(all_labels)

    print(f"--> Finished. Found {X.shape[0]} instances. Shape: {X.shape}")
    return X, y


def load_data(args: CLIArgs) -> dict:
    """
    Main entry point for loading EEG data.

    Based on the mode, it loads the appropriate dataset splits.
    - 'train' mode: Loads and returns both 'train' and 'validation' data.
    - 'test' mode: Loads and returns 'test' data.

    Args:
        args (CLIArgs): The command-line arguments parsed from the user input.
        - data_path (str): The root directory of the dataset.
        - task (str): The task to load. One of 'MI', 'SSVEP'.
        - mode (str): The dataset split to load. One of 'train', 'test'.

    Returns:
        dict: A dictionary containing the loaded data.
              - For 'train' mode: {'train': (X_train, y_train), 'validation': (X_val, y_val)}
              - For 'test' mode:  {'test': (X_test, y_test)}
    """
    print(
        f"\n{'*' * 10} Starting data load "
        f"for TASK = '{'test' if args.test else 'train'}', "
        f"MODE = '{args.task}' "
        f"{'*' * 10}\n"
    )

    loaded_data = {}

    if not args.test:
        # --- Load Training Data ---
        try:
            train_meta_path = os.path.join(args.data_path, "train.csv")
            train_metadata_df = pd.read_csv(train_meta_path)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Metadata file not found: {train_meta_path}"
            ) from exc

        # Filter metadata for the specific task
        train_metadata_df = train_metadata_df[train_metadata_df["task"] == args.task]
        if not train_metadata_df.empty:
            X_train_np, y_train_np = _load_single_split(
                "train", args.task, train_metadata_df, args.data_path
            )
            loaded_data["train"] = (X_train_np, y_train_np)
        else:
            print(f"--> No 'train' data found for task '{args.task}'.")
            loaded_data["train"] = (np.array([]), np.array([]))

        # --- Load Validation Data ---
        try:
            val_meta_path = os.path.join(args.data_path, "validation.csv")
            val_metadata_df = pd.read_csv(val_meta_path)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Metadata file not found: {val_meta_path}"
            ) from exc

        val_metadata_df = val_metadata_df[val_metadata_df["task"] == args.task]
        if not val_metadata_df.empty:
            X_val_np, y_val_np = _load_single_split(
                "validation", args.task, val_metadata_df, args.data_path
            )
            loaded_data["validation"] = (X_val_np, y_val_np)
        else:
            print(f"--> No 'validation' data found for task '{args.task}'.")
            loaded_data["validation"] = (np.array([]), np.array([]))

    else:
        # --- Load Test Data ---
        try:
            test_meta_path = os.path.join(args.data_path, "test.csv")
            test_metadata_df = pd.read_csv(test_meta_path)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Metadata file not found: {test_meta_path}"
            ) from exc

        test_metadata_df = test_metadata_df[test_metadata_df["task"] == args.task]
        if not test_metadata_df.empty:
            X_test_np, y_test_np = _load_single_split(
                "test", args.task, test_metadata_df, args.data_path
            )
            loaded_data["test"] = (X_test_np, y_test_np)
        else:
            print(f"--> No 'test' data found for task '{args.task}'.")
            loaded_data["test"] = (np.array([]), np.array([]))

    print("*** Data loading complete. ***")
    return loaded_data


if __name__ == "__main__":
    cli_args = CLIArgs(data_path="data/", task="MI", test=False)
    DATA_ROOT = cli_args.data_path

    if not os.path.isdir(DATA_ROOT):
        raise FileNotFoundError(
            f"Dataset path '{DATA_ROOT}' does not exist. "
            "Please ensure the dataset is available or change the DATA_ROOT variable."
        )

    training_data = load_data(cli_args)

    X_train, y_train = training_data["train"]
    X_val, y_val = training_data["validation"]

    print("\n--- Results for MI Training Load ---")
    print(f"Train MI data shape: {X_train.shape}")
    print(f"Train MI labels shape: {y_train.shape}")
    print(f"Validation MI data shape: {X_val.shape}")
    print(f"Validation MI labels shape: {y_val.shape}")
    print("-" * 50)

    cli_args.test = True  # Set to test mode
    test_data = load_data(args=cli_args)

    X_test, y_test = test_data["test"]  # y_test will be empty

    print("\n--- Results for SSVEP Test Load ---")
    print(f"Test SSVEP data shape: {X_test.shape}")
    print(f"Test SSVEP labels shape: {y_test.shape} (as expected for test mode)")
    print("-" * 50)
