from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy
from braindecode.datasets import MOABBDataset
from braindecode.preprocessing import (
    Preprocessor,
    create_windows_from_events,
    preprocess,
)
from numpy import multiply
from scipy.signal import filtfilt
from sklearn.preprocessing import StandardScaler

# --- Full Robust Detrending Utilities (Unchanged) ---
def demean(x_data, weights=None, inplace=False):
    original_ndim = x_data.ndim
    if not inplace:
        x_data = x_data.copy()
    if x_data.ndim == 1:
        x_data = x_data[:, np.newaxis] 
        if weights is not None and weights.ndim == 1:
            weights = weights[:, np.newaxis] 
    if x_data.ndim != 2: 
        raise ValueError(f"demean expects 1D or 2D x_data, got {original_ndim}D")
    if weights is None or not np.any(weights) or np.sum(weights) < 1e-9:
        mean_x = np.mean(x_data, axis=0, keepdims=True)
    else:
        if weights.shape[0] != x_data.shape[0]:
            raise ValueError(f"Weight time samples ({weights.shape[0]}) != data time samples ({x_data.shape[0]}) in demean.")
        if weights.shape[1] != x_data.shape[1] and weights.shape[1] != 1: 
            raise ValueError(f"Weight channels ({weights.shape[1]}) incompatible with data channels ({x_data.shape[1]}) in demean.")
        weighted_sum = np.sum(x_data * weights, axis=0, keepdims=True)
        sum_of_weights = np.sum(weights, axis=0, keepdims=True)
        mean_x = np.zeros_like(weighted_sum)
        valid_idx = sum_of_weights > 1e-9 
        mean_x[valid_idx] = weighted_sum[valid_idx] / sum_of_weights[valid_idx]
    x_data -= mean_x
    return x_data
def pca_from_cov(covariance_matrix, max_components=None, eigenvalue_threshold=None):
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
    sorted_indices = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[sorted_indices]
    eigenvectors = eigenvectors[:, sorted_indices]
    if eigenvalue_threshold is not None:
        kept_indices = eigenvalues > eigenvalue_threshold
        eigenvalues = eigenvalues[kept_indices]
        eigenvectors = eigenvectors[:, kept_indices]
    if max_components is not None and eigenvectors.shape[1] > max_components:
        eigenvalues = eigenvalues[:max_components]
        eigenvectors = eigenvectors[:, :max_components]
    return eigenvectors, eigenvalues
def _check_and_prepare_weights(w_initial, x_data_2d):
    if w_initial is None: return np.array([]) 
    w_arr = np.asarray(w_initial)
    if w_arr.ndim == 0: return np.full(x_data_2d.shape, w_arr.item())
    if w_arr.ndim == 1: 
        if w_arr.shape[0] != x_data_2d.shape[0]: raise ValueError(f"1D weights length ({w_arr.shape[0]}) must match data time samples ({x_data_2d.shape[0]}).")
        return w_arr[:, np.newaxis] 
    if w_arr.ndim == 2:
        if w_arr.shape[0] != x_data_2d.shape[0]: raise ValueError(f"2D weights time samples ({w_arr.shape[0]}) must match data time samples ({x_data_2d.shape[0]}).")
        if w_arr.shape[1] != 1 and w_arr.shape[1] != x_data_2d.shape[1]: raise ValueError(f"2D weights channels ({w_arr.shape[1]}) must be 1 or match data channels ({x_data_2d.shape[1]}).")
        return w_arr 
    raise ValueError(f"Weights have an unsupported ndim: {w_arr.ndim}.")
def regress(x_2d, r_2d, w_prepared=None, pca_eigval_thresh=1e-7):
    n_times, n_chans_x = x_2d.shape
    _n_times_r, n_regs_r = r_2d.shape
    if n_times != _n_times_r: raise ValueError(f"Time dimension mismatch: x_2d ({n_times}) vs r_2d ({_n_times_r})")
    x_demeaned = demean(x_2d, w_prepared, inplace=False)
    r_demeaned = demean(r_2d.copy())
    beta_coeffs = np.zeros((n_regs_r, n_chans_x))
    if not np.any(w_prepared):
        cov_r = r_demeaned.T @ r_demeaned
        V_r, _ = pca_from_cov(cov_r, eigenvalue_threshold=pca_eigval_thresh)
        if V_r.shape[1] > 0:
            r_projected = r_demeaned @ V_r
            beta_pca = np.linalg.lstsq(r_projected, x_demeaned, rcond=None)[0]
            beta_coeffs = V_r @ beta_pca
    else:
        for i in range(n_chans_x):
            chan_weights = w_prepared[:, i:i+1] if w_prepared.shape[1] > 1 else w_prepared
            r_weighted = r_demeaned * chan_weights
            x_weighted = x_demeaned[:, i:i+1] * chan_weights
            cov_r_w = r_weighted.T @ r_weighted
            V_r_w, _ = pca_from_cov(cov_r_w, eigenvalue_threshold=pca_eigval_thresh)
            if V_r_w.shape[1] > 0:
                r_proj_w = r_weighted @ V_r_w
                beta_pca_w = np.linalg.lstsq(r_proj_w, x_weighted, rcond=None)[0]
                beta_coeffs[:, i] = (V_r_w @ beta_pca_w).flatten()
    return beta_coeffs, r_demeaned @ beta_coeffs
def detrend(x_input, order, w_initial=None, basis="polynomials", threshold_std=3, n_iterations=4):
    original_shape = x_input.shape
    is_3d = x_input.ndim == 3
    if is_3d:
        n_t, n_c, n_tr = x_input.shape
        x_proc = x_input.transpose(0, 2, 1).reshape(n_t * n_tr, n_c, order='F')
    else:
        x_proc = np.asarray(x_input).copy()
        if x_proc.ndim == 1: x_proc = x_proc[:, np.newaxis]
    n_times, n_channels = x_proc.shape
    weights = _check_and_prepare_weights(w_initial, x_proc)
    time_vec = np.linspace(-1, 1, n_times)
    if basis == "polynomials": regressors = np.vstack([time_vec**o for o in range(1, order + 1)]).T
    elif basis == "sinusoids": regressors = np.hstack([np.sin(2*np.pi*(o+1)*time_vec/2)[:,np.newaxis] for o in range(order)] + [np.cos(2*np.pi*(o+1)*time_vec/2)[:,np.newaxis] for o in range(order)])
    else: raise ValueError(f"Unknown basis: {basis}")
    estimated_trend = np.zeros_like(x_proc)
    for i in range(n_iterations):
        _, estimated_trend = regress(x_proc, regressors, weights)
        residuals = x_proc - estimated_trend
        if i == n_iterations-1 or threshold_std <= 0: break
        std_devs = np.std(residuals, axis=0)
        outlier_mask = np.abs(residuals) > (threshold_std * std_devs)
        new_weights = np.ones_like(x_proc); new_weights[outlier_mask] = 0
        if not np.any(weights): weights = new_weights
        else: weights = np.minimum(weights, new_weights)
    detrended_x = x_proc - estimated_trend
    if is_3d: detrended_x = detrended_x.reshape(n_t, n_tr, n_c, order='F').transpose(0, 2, 1)
    else: detrended_x = detrended_x.reshape(original_shape)
    return detrended_x, weights, regressors

print("Full detrending utilities defined.")

# --- Core Data Loading & Preprocessing Functions ---
def baseline_correct_epochs(epochs_data: np.ndarray, sfreq: float, baseline_window_sec: Tuple[float, float]) -> np.ndarray:
    if epochs_data.ndim != 3: raise ValueError(f"epochs_data must be 3D (epochs, channels, samples), got {epochs_data.shape}")
    n_epochs, n_channels, n_times = epochs_data.shape
    start_sec, end_sec = baseline_window_sec
    baseline_start_sample = 0 if start_sec is None else int(np.round(start_sec * sfreq))
    baseline_end_sample = n_times if end_sec is None else int(np.round(end_sec * sfreq))
    baseline_start_sample = np.clip(baseline_start_sample, 0, n_times); baseline_end_sample = np.clip(baseline_end_sample, 0, n_times)
    if baseline_start_sample >= baseline_end_sample: return epochs_data
    baseline_data = epochs_data[:, :, baseline_start_sample:baseline_end_sample]
    mean_baseline = np.mean(baseline_data, axis=2, keepdims=True)
    return epochs_data - mean_baseline

def per_channel_zscore(X_train, X_val, X_test):
    if X_train is None or X_train.shape[0] == 0: return X_train, X_val, X_test
    scalers = [StandardScaler() for _ in range(X_train.shape[1])]
    X_train_s = np.array([scalers[i].fit_transform(X_train[:, i, :]) for i in range(X_train.shape[1])]).transpose(1, 0, 2)
    X_val_s = np.array([scalers[i].transform(X_val[:, i, :]) for i in range(X_val.shape[1])]).transpose(1, 0, 2) if X_val is not None and X_val.shape[0]>0 else X_val
    X_test_s = np.array([scalers[i].transform(X_test[:, i, :]) for i in range(X_test.shape[1])]).transpose(1, 0, 2) if X_test is not None and X_test.shape[0]>0 else X_test
    return X_train_s, X_val_s, X_test_s

def per_trial_zscore(data_array):
    if data_array is None or data_array.shape[0] == 0: return data_array
    mean = np.mean(data_array, axis=(1, 2), keepdims=True)
    std = np.std(data_array, axis=(1, 2), keepdims=True)
    std[std == 0] = 1e-9
    return (data_array - mean) / std

def bandpass_cheby2(data_val, low_cut_hz, high_cut_hz, fs, n=6, rs=60):
    nyq = 0.5 * fs
    if high_cut_hz >= nyq: high_cut_hz = nyq - 1
    if low_cut_hz <= 0 or low_cut_hz >= high_cut_hz: low_cut_hz = high_cut_hz - 1
    if low_cut_hz <=0: raise ValueError("low_cut_hz became non-positive.")
    b, a = scipy.signal.cheby2(N=n, rs=rs, Wn=[low_cut_hz, high_cut_hz], btype="bandpass", fs=fs)
    return filtfilt(b, a, data_val, axis=-1, padlen=3 * (max(len(b), len(a)) - 1))

# <<< FIX: Restored the full implementation of load_bcic >>>
def load_bcic(dataset_id: str, subject_id: int, preprocessing_dict: Dict, verbose: str = "WARNING"):
    dataset_name = "BNCI2014_001" if dataset_id == "2a" else "BNCI2014_004"
    dataset = MOABBDataset(dataset_name, subject_ids=[subject_id])
    
    preprocessors = [Preprocessor("pick_types", eeg=True, meg=False, stim=False, verbose=verbose)]
    if preprocessing_dict.get("apply_amplitude_scaling", False):
        preprocessors.append(Preprocessor(lambda data: multiply(data, preprocessing_dict.get("amplitude_scale_factor", 1.0))))
    if preprocessing_dict.get("apply_bandpass_filter", False):
        preprocessors.append(Preprocessor("filter", l_freq=preprocessing_dict.get("low_cut"), h_freq=preprocessing_dict.get("high_cut"), verbose=verbose))
    if preprocessing_dict.get("apply_resampling", False):
        preprocessors.append(Preprocessor("resample", sfreq=preprocessing_dict.get("sfreq"), verbose=verbose))
    
    preprocess(dataset, preprocessors)
    
    sfreq = dataset.datasets[0].raw.info["sfreq"]
    start_samp = int(preprocessing_dict.get("start", 0.0) * sfreq)
    stop_samp = int(preprocessing_dict.get("stop", 4.0) * sfreq)
    
    windows_dataset = create_windows_from_events(dataset, trial_start_offset_samples=start_samp, trial_stop_offset_samples=stop_samp, preload=True, verbose=verbose)
    
    splitted_ds = windows_dataset.split('session')
    
    X_train_list, y_train_list = [], []
    X_test_list, y_test_list = [], []

    for session_key, session_data in splitted_ds.items():
        X_list_session, y_list_session = [], []
        for x, y, _ in session_data:
            X_list_session.append(x)
            y_list_session.append(y)

        if not X_list_session:
            continue
            
        X_session = np.stack(X_list_session)
        y_session = np.array(y_list_session)
        
        if preprocessing_dict.get("apply_detrending", False):
            X_session_t = X_session.transpose(2, 1, 0)
            X_detrended, _, _ = detrend(X_session_t, order=preprocessing_dict["detrend_order"], basis=preprocessing_dict["detrend_basis"])
            X_session = X_detrended.transpose(2, 1, 0)

        if preprocessing_dict.get("apply_baseline_correction", False):
            X_session = baseline_correct_epochs(X_session, sfreq, preprocessing_dict["baseline_window_sec"])

        if 'train' in session_key:
            X_train_list.append(X_session)
            y_train_list.append(y_session)
        elif 'test' in session_key:
            X_test_list.append(X_session)
            y_test_list.append(y_session)
            
    X_train = np.concatenate(X_train_list) if X_train_list else np.array([])
    y_train = np.concatenate(y_train_list) if y_train_list else np.array([])
    X_test = np.concatenate(X_test_list) if X_test_list else np.array([])
    y_test = np.concatenate(y_test_list) if y_test_list else np.array([])
    
    return X_train, y_train, X_test, y_test

def _process_session_data_tc_aic3(session_df_group: pd.DataFrame, full_eeg_data_df: pd.DataFrame, 
                                  desired_channels: List[str], pp_params: Dict, session_file_id: str
                                  ) -> Tuple[List[np.ndarray], List[int], List[str]]: 
    X_session, y_session, processed_trial_ids = [], [], []
    sfreq = pp_params['sfreq']
    eeg_data_np = full_eeg_data_df[desired_channels].values.T.astype(np.float32)
    if pp_params.get("apply_car", False): eeg_data_np = eeg_data_np - eeg_data_np.mean(axis=0, keepdims=True)
    if pp_params.get("apply_amplitude_scaling", False): eeg_data_np *= pp_params.get("amplitude_scale_factor", 1.0)
    if pp_params.get("apply_bandpass_filter", False): eeg_data_np = bandpass_cheby2(eeg_data_np, pp_params.get('low_cut'), pp_params.get('high_cut'), fs=sfreq)
    for _, row in session_df_group.iterrows():
        samples_per_trial = int(9 * sfreq) if row['task'] == 'MI' else int(7 * sfreq)
        start_idx = (int(row['trial']) - 1) * samples_per_trial; end_idx = start_idx + samples_per_trial
        if not (0 <= start_idx < end_idx <= eeg_data_np.shape[1]): continue
        trial_data = eeg_data_np[:, start_idx:end_idx]
        win_start = int(pp_params['window_start_sec'] * sfreq); win_end = int(pp_params['window_end_sec'] * sfreq)
        if not (0 <= win_start < win_end <= trial_data.shape[1]): continue
        windowed_trial = trial_data[:, win_start:win_end]
        if pp_params.get("apply_baseline_correction", False): windowed_trial = baseline_correct_epochs(windowed_trial[None, ...], sfreq, pp_params["baseline_window_sec"])[0]
        X_session.append(windowed_trial); processed_trial_ids.append(row['id'])
        label_map = {'MI': {'Left': 0, 'Right': 1}, 'SSVEP': {'Left': 0, 'Right': 1, 'Forward': 2, 'Backward': 3}}
        y_session.append(label_map.get(row['task'], {}).get(row.get('label'), -1))
    return X_session, y_session, processed_trial_ids