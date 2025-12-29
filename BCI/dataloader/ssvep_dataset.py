import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import LabelEncoder

from BCI.configs import ssvep_config
from BCI.dataset.preprocessing.filters import bandpass_filter
from BCI.dataset.preprocessing.signal_processing import detrend

class SSVEPDataset(Dataset):
    def __init__(self, csv_file_name, base_path, task='SSVEP',
                 filter_bank_bands=None, is_train_set=True, stimulus_classes_order=None, is_test_set=False,
                 apply_augmentation=False, aug_noise_factor=0.01, aug_scale_range=(0.9, 1.1),
                 augmentation_multiplier=1,
                 # Flags from Cell 1
                 apply_baseline_correction=True, 
                 apply_amplitude_scaling=True, 
                 amplitude_scale_divisor=100.0,
                 apply_normalization=False,
                 # Robust Detrending parameters from Cell 1
                 apply_robust_detrend=False, 
                 robust_detrend_order=1,
                 robust_detrend_threshold=3, # This name matches the config flag
                 robust_detrend_niter=4      # This name matches the config flag
                 ):
        self.csv_file_name = csv_file_name
        self.metadata_df = pd.read_csv(os.path.join(base_path, csv_file_name))
        self.metadata_df = self.metadata_df[self.metadata_df['task'] == task].reset_index(drop=True)

        self.base_path = base_path
        self.is_train_set = is_train_set
        self.is_test_set = is_test_set

        self.apply_augmentation = apply_augmentation and self.is_train_set
        self.aug_noise_factor = aug_noise_factor
        self.aug_scale_range = aug_scale_range
        
        self.augmentation_multiplier = augmentation_multiplier if self.apply_augmentation and augmentation_multiplier > 0 else 1
        
        self.apply_baseline_correction = apply_baseline_correction
        self.apply_amplitude_scaling = apply_amplitude_scaling
        self.amplitude_scale_divisor = amplitude_scale_divisor
        self.apply_normalization = apply_normalization
        self.apply_robust_detrend = apply_robust_detrend
        self.robust_detrend_order = robust_detrend_order
        self.detrend_threshold_for_call = robust_detrend_threshold 
        self.detrend_niter_for_call = robust_detrend_niter
        
        if self.apply_robust_detrend:
            if 'detrend' not in globals(): 
                print(f"WARNING: Dataset ({csv_file_name}): Robust Detrending was requested, but 'detrend' function is not defined. Detrending will be SKIPPED.")
                self.apply_robust_detrend = False
            else:
                print(f"Dataset ({csv_file_name}) will apply Robust Detrending: order={self.robust_detrend_order}, thresh={self.detrend_threshold_for_call}, n_iter={self.detrend_niter_for_call}")
        
        self.eeg_channels = ssvep_config.EEG_CHANNELS_TO_USE
        if len(self.eeg_channels) != ssvep_config.NUM_EEG_CHANNELS:
             print(f"CRITICAL WARNING: SSVEPDataset init: eeg_channels length {len(self.eeg_channels)} "
                   f"differs from global NUM_EEG_CHANNELS {ssvep_config.NUM_EEG_CHANNELS}.")

        if filter_bank_bands is None: raise ValueError("filter_bank_bands must be provided.")
        self.filter_bank_bands = filter_bank_bands
        self.num_fb_branches = len(filter_bank_bands)
        if self.num_fb_branches != ssvep_config.NUM_FILTER_BANK_BRANCHES:
             raise ValueError("Filter bank branches mismatch with global config.")

        if stimulus_classes_order is None and not self.is_test_set:
            raise ValueError("stimulus_classes_order needed for non-test sets.")
        if stimulus_classes_order:
            self.label_encoder = LabelEncoder()
            self.label_encoder.fit(stimulus_classes_order)
        else: self.label_encoder = None
            
        if self.is_train_set and self.augmentation_multiplier > 1:
            print(f"Dataset ({csv_file_name}) configured for training with augmentation multiplier: {self.augmentation_multiplier}. "
                  f"Original size: {len(self.metadata_df)}, Effective size: {len(self.metadata_df) * self.augmentation_multiplier}")
        elif self.is_train_set and self.apply_augmentation:
             print(f"Dataset ({csv_file_name}) configured for training with basic augmentation (multiplier=1).")

        # Initialize session cache to store session data
        self.session_cache = {}

    def _augment_signal(self, signal_np):
        if self.aug_scale_range and (self.aug_scale_range[0] < self.aug_scale_range[1]):
            scale = np.random.uniform(self.aug_scale_range[0], self.aug_scale_range[1])
            signal_np = signal_np * scale
        if self.aug_noise_factor > 0:
            signal_std = signal_np.std(axis=-1, keepdims=True)
            epsilon = 1e-8
            noise_magnitude_per_channel = np.where(signal_std < epsilon, epsilon, signal_std) * self.aug_noise_factor
            noise = np.random.normal(0, 1, signal_np.shape) * noise_magnitude_per_channel
            signal_np = signal_np + noise
        return signal_np

    def _baseline_correct_signal(self, signal_np):
        mean = signal_np.mean(axis=-1, keepdims=True)
        return signal_np - mean

    def _scale_amplitude(self, signal_np):
        if self.amplitude_scale_divisor != 0:
            return signal_np / self.amplitude_scale_divisor
        return signal_np

    def _normalize_signal(self, signal_np): # Z-score
        mean = signal_np.mean(axis=-1, keepdims=True)
        std = signal_np.std(axis=-1, keepdims=True)
        epsilon = 1e-8
        normalized_signal = (signal_np - mean) / (std + epsilon)
        return normalized_signal

    def __len__(self):
        if self.is_train_set and self.apply_augmentation and self.augmentation_multiplier > 1:
            return len(self.metadata_df) * self.augmentation_multiplier
        else:
            return len(self.metadata_df)

    def __getitem__(self, idx):
        actual_idx_to_load = idx
        if self.is_train_set and self.apply_augmentation and self.augmentation_multiplier > 1:
            actual_idx_to_load = idx // self.augmentation_multiplier

        row = self.metadata_df.iloc[actual_idx_to_load]
        subject_id, session_num, trial_num_1_idx, id_val = row['subject_id'], row['trial_session'], row['trial'], row['id']

        if self.is_test_set: dataset_subfolder = 'test'
        elif self.is_train_set: dataset_subfolder = 'train'
        else: dataset_subfolder = 'validation'

        # Create a unique key for the session
        session_key = f"{subject_id}_{row['task']}_{session_num}"

        # Check if session data is already in the cache; if not, load and store it
        if session_key not in self.session_cache:
            eeg_file_path = os.path.join(self.base_path, row['task'], dataset_subfolder, subject_id, str(session_num), 'EEGdata.csv')
            if not os.path.exists(eeg_file_path):
                raise FileNotFoundError(f"EEG file not found: {eeg_file_path}")
            eeg_session_df = pd.read_csv(eeg_file_path)
            self.session_cache[session_key] = eeg_session_df
        else:
            eeg_session_df = self.session_cache[session_key]

        # Extract the specific trial's data from the cached session DataFrame
        start_sample_idx = (trial_num_1_idx - 1) * ssvep_config.SAMPLES_PER_TRIAL_SSVEP
        end_sample_idx = start_sample_idx + ssvep_config.SAMPLES_PER_TRIAL_SSVEP
        if end_sample_idx > len(eeg_session_df):
            raise ValueError(f"Trial {trial_num_1_idx} in {eeg_file_path} exceeds file length.")
        trial_data_pd = eeg_session_df.iloc[start_sample_idx:end_sample_idx]
        
        eeg_trial_raw = trial_data_pd[self.eeg_channels].values.T.copy() 

        if eeg_trial_raw.shape[0] != ssvep_config.NUM_EEG_CHANNELS:
            raise ValueError(f"Raw EEG trial channel count mismatch. Expected {ssvep_config.NUM_EEG_CHANNELS}, got {eeg_trial_raw.shape[0]}")
        if eeg_trial_raw.shape[1] != ssvep_config.SAMPLES_PER_TRIAL_SSVEP:
             raise ValueError(f"Raw EEG trial sample count mismatch. Expected {ssvep_config.SAMPLES_PER_TRIAL_SSVEP}, got {eeg_trial_raw.shape[1]}")

        eeg_for_processing = eeg_trial_raw.T.astype(np.float64) 

        if self.apply_robust_detrend and 'detrend' in globals():
            try:

                detrended_eeg_T, _final_w, _r_basis = detrend(
                    x_input=eeg_for_processing, # First argument is data
                    order=self.robust_detrend_order,
                    w_initial=None, 
                    basis="polynomials",
                    threshold_std=self.detrend_threshold_for_call,
                    n_iterations=self.detrend_niter_for_call,    
                    show_plot=False 
                )
                eeg_after_detrend_or_raw = detrended_eeg_T 
            except Exception as e:
                print(f"Error during robust detrending for trial {id_val} (subject {subject_id}, session {session_num}, trial_idx {trial_num_1_idx}): {e}. Skipping detrending for this trial.")
                eeg_after_detrend_or_raw = eeg_for_processing 
        else:
            eeg_after_detrend_or_raw = eeg_for_processing

        eeg_processed = eeg_after_detrend_or_raw.T 
        eeg_processed = eeg_processed.astype(np.float64) #
        
        if self.apply_baseline_correction:
            eeg_processed = self._baseline_correct_signal(eeg_processed)
        
        if self.apply_amplitude_scaling:
            eeg_processed = self._scale_amplitude(eeg_processed)
            
        if self.apply_augmentation: 
            eeg_processed = self._augment_signal(eeg_processed)
            
        if self.apply_normalization:
            eeg_processed = self._normalize_signal(eeg_processed)

        eeg_trial_fb_filtered = np.zeros((self.num_fb_branches, ssvep_config.NUM_EEG_CHANNELS, ssvep_config.SAMPLES_PER_TRIAL_SSVEP), dtype=np.float32)
        for i, (lowcut, highcut) in enumerate(self.filter_bank_bands):
            filtered_branch = bandpass_filter(eeg_processed, lowcut, highcut, ssvep_config.SAMPLING_RATE, order=5)
            eeg_trial_fb_filtered[i] = filtered_branch.copy()

        eeg_trial_for_mlst_base = eeg_processed.copy() 
        eeg_trial_for_mlst_filtered = bandpass_filter(eeg_trial_for_mlst_base, 5, 45, ssvep_config.SAMPLING_RATE, order=5)
        eeg_trial_for_mlst_contiguous = eeg_trial_for_mlst_filtered.copy().astype(np.float32)
        
        label_encoded = -1
        if not self.is_test_set and 'label' in row:
            label_str = row['label']
            if pd.isna(label_str): raise ValueError(f"Missing label for {id_val} in {self.csv_file_name}.")
            try:
                if self.label_encoder: label_encoded = self.label_encoder.transform([label_str])[0]
            except ValueError as e: raise ValueError(f"Label '{label_str}' error: {e}")
        
        return (torch.tensor(eeg_trial_fb_filtered, dtype=torch.float32),
                torch.tensor(eeg_trial_for_mlst_contiguous, dtype=torch.float32),
                torch.tensor(label_encoded, dtype=torch.long),
                torch.tensor(id_val, dtype=torch.long))