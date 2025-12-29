import torch

# --- General Configuration ---
USE_CUDA = torch.cuda.is_available()
RANDOM_STATE = 42 # For reproducibility

# --- Pre-training Configuration (for BCIC IV 2b) ---
PRETRAIN_DATASET_ID = "2b"
PRETRAIN_SUBJECT_ID = 1
PRETRAIN_NUM_CLASSES = 2

# Model Architectural Hyperparameters for Pre-training (Encoder Structure)
PRETRAIN_MODEL_PARAMS = {
    "F1": 12, "F2": 48, "time_kernel1": 75,
    "pool_kernels": [60, 120, 240],
    "encoder_dropout_rate": 0.3, # Added dropout for regularization
}

# Data Preprocessing for Pre-training
PRETRAIN_PREPROCESSING_PARAMS = {
    "sfreq": 250, "low_cut": 4, "high_cut": 40, "start": 0.0, "stop": 3.96,
    "apply_bandpass_filter": True, "apply_resampling": True,      
    "apply_amplitude_scaling": True, "amplitude_scale_factor": 1e6, 
    "apply_baseline_correction": True, "baseline_window_sec": (None, 0.0), 
    "apply_detrending": False, "detrend_order": 1, "detrend_basis": "polynomials",
    "detrend_threshold_std": 3, "detrend_n_iterations": 4,
    "z_scale": False, 
}

# Training Hyperparameters for Pre-training
PRETRAIN_TRAINING_PARAMS = {
    "n1_epochs": 200, "ne_patience": 25, "n2_epochs": 100, # Increased patience for kappa
    "batch_size": 256, "learning_rate": 0.001, "weight_decay": 0.1,
    "dpl_proto_loss_weight": 0.001, "dpl_icp_reg_loss_weight": 0.00001,
}

# --- Fine-tuning Configuration (for TC-AIC3) ---
FINETUNE_TASK_TYPE = "MI"
FINETUNE_NUM_CLASSES = 2
FINETUNE_WINDOW_START_SEC = 0.1
FINETUNE_WINDOW_END_SEC = 4.5
FINETUNE_SELECTED_CHANNELS = ["C3", "CZ", "C4"]
# FINETUNE_TC_AIC3_BASE_PATH = "/kaggle/input/eeg-copy"
FINETUNE_TC_AIC3_BASE_PATH = "BCI/dataset/data"
# <<< --- NEW: List of subject IDs (integers) to exclude from fine-tuning --- >>>
FINETUNE_EXCLUDE_SUBJECTS = [8,7,21,24] # e.g., [5, 12] to remove subjects 5 and 12

# Model Architecture for Fine-tuning
FINETUNE_MODEL_PARAMS = {
    "F1": 12, "F2": 48, "time_kernel1": 75,
    "pool_kernels": [60, 120, 240],
    "encoder_dropout_rate": 0.5, # Higher dropout for the target task
}

# Fine-tuning Freezing Strategy
FINETUNE_FREEZE_STRATEGY = 'partial' 

# Fine-tuning Preprocessing
FINETUNE_PREPROCESSING_PARAMS = {
    "sfreq": 250, "low_cut": 8, "high_cut": 30,
    "window_start_sec": FINETUNE_WINDOW_START_SEC, "window_end_sec": FINETUNE_WINDOW_END_SEC,
    "apply_bandpass_filter": True,
    "apply_resampling": True, 
    "apply_amplitude_scaling": True, "amplitude_scale_factor": 100,
    "apply_baseline_correction": True, "baseline_window_sec": (0.0, 0.4), 
    "apply_detrending": False,
    # Normalization Strategy Booleans
    "apply_car": False,
    "apply_per_channel_zscore": True,
    "apply_per_trial_zscore": False,
    # <<< --- NEW: Pass the exclusion list to the data loader --- >>>
    "exclude_subjects": FINETUNE_EXCLUDE_SUBJECTS,
}

# Fine-tuning Augmentation
FINETUNE_APPLY_AUGMENTATION = False
FINETUNE_AUGMENTATION_FACTOR = 4 
FINETUNE_AUGMENTATION_PARAMS = {"noise_std_factor": 0.1, "max_shift_samples": 1, "scale_range": [0.9, 1.1]}

# Fine-tuning Training
PRETRAINED_MODEL_FOR_FINETUNING_PATH = "best_model_phase1_kappa.pth"
BEST_FINETUNED_MODEL_SAVE_PATH = f"best_finetuned_model_{FINETUNE_TASK_TYPE}.pth"
FINETUNE_TRAINING_PARAMS = {
    "epochs": 200, "patience": 70, "batch_size": 128,
    "learning_rate": 0.00009, "weight_decay": 0.1,
    "dpl_proto_loss_weight": 0.001, "dpl_icp_reg_loss_weight": 0.0001,
}

def get_device():
    return torch.device("cuda" if USE_CUDA else "cpu")

if __name__ == '__main__':
    print(f"--- Configuration Check (CUDA: {USE_CUDA}, Device: {get_device()}) ---")
    print(f"\n--- Pre-training Configs ---\n  Model Arch: {PRETRAIN_MODEL_PARAMS}")
    print(f"  Best model save path: {PRETRAINED_MODEL_FOR_FINETUNING_PATH}")
    print(f"\n--- Fine-tuning Configs ---\n  Task: {FINETUNE_TASK_TYPE}, Freeze Strategy: '{FINETUNE_FREEZE_STRATEGY}'")
    print(f"  Subjects to Exclude: {FINETUNE_EXCLUDE_SUBJECTS}")
    print(f"  Model Arch: {FINETUNE_MODEL_PARAMS}\n  Preprocessing: {FINETUNE_PREPROCESSING_PARAMS}")
