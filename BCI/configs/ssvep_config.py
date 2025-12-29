import torch

# --- Global Settings ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Dataset & Preprocessing Configurations ---
DEFAULT_BASE_PATH = '/dataset/data' # Default, can be overridden by args
SSVEP_FREQS = {'Forward': 7, 'Backward': 8, 'Left': 10, 'Right': 13}
STIMULUS_CLASSES = ['Forward', 'Backward', 'Left', 'Right']
EEG_CHANNELS_TO_USE = ['FZ', 'C3', 'CZ', 'C4', 'PZ', 'PO7', 'OZ', 'PO8']
NUM_EEG_CHANNELS = len(EEG_CHANNELS_TO_USE)
NUM_STIMULI = len(STIMULUS_CLASSES)

# --- Trial Specifications ---
SAMPLING_RATE = 250
TRIAL_DURATION_SSVEP = 7
SAMPLES_PER_TRIAL_SSVEP = int(TRIAL_DURATION_SSVEP * SAMPLING_RATE)

# --- Preprocessing Flags (Defaults) ---
APPLY_BASELINE_CORRECTION_CONFIG = True
APPLY_AMPLITUDE_SCALING_CONFIG = True
AMPLITUDE_SCALE_DIVISOR = 100.0
APPLY_NORMALIZATION_CONFIG = False
APPLY_ROBUST_DETREND_CONFIG = True
ROBUST_DETREND_ORDER_CONFIG = 1
ROBUST_DETREND_THRESHOLD_CONFIG = 3
ROBUST_DETREND_NITER_CONFIG = 4

# --- Filter Bank ---
FILTER_BANK_BANDS = [(6, 16), (13, 27), (20, 45)]
NUM_FILTER_BANK_BRANCHES = len(FILTER_BANK_BANDS)

# --- Model Hyperparameters (Defaults) ---
NUM_HARMONICS = 3
NUM_F1_FILTERS_INITIAL = 64
NUM_F2_FILTERS_INITIAL = 64
NUM_FM_FILTERS_INITIAL = 64
POOLED_TIME_DIM_MODEL = 8
K_TIME_1 = 10
K_TIME_2 = 2

# --- Training Hyperparameters (Defaults) ---
SEED = 42
BATCH_SIZE = 128
LEARNING_RATE = 1e-4
WEIGHT_DECAY_CONFIG = 5e-1
DROPOUT_RATE_CONV_BLOCK = 0.35
DROPOUT_RATE_FC = 0.2
EPOCHS = 75
SMOOTHING_ALPHA = 0.01

# --- Augmentation Parameters (Defaults) ---
AUG_NOISE_FACTOR_CONFIG = 0.05
AUG_SCALE_RANGE_CONFIG = (0.8, 1.2)
AUGMENTATION_MULTIPLIER_CONFIG = 5

# --- Class Weights (Calculated from notebook analysis) ---
# Counts: Forward: 580, Backward: 636, Left: 585, Right: 599
CLASS_COUNTS = [580, 636, 585, 599]
TOTAL_SAMPLES = sum(CLASS_COUNTS)
NUM_CLASSES_GLOBAL = len(STIMULUS_CLASSES)
CLASS_WEIGHTS_VALUES = [TOTAL_SAMPLES / (NUM_CLASSES_GLOBAL * count) for count in CLASS_COUNTS]
CLASS_WEIGHTS_TENSOR = torch.tensor(CLASS_WEIGHTS_VALUES, dtype=torch.float32).to(DEVICE)
