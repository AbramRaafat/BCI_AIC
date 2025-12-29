import torch
import numpy as np

from BCI.configs import ssvep_config



# --- MLST Implementation ---
def generate_sine_cosine_references(freqs_ordered_list, Nh, Ns, fs):
    Nf = len(freqs_ordered_list)
    references = np.zeros((Nf, 2 * Nh, Ns))
    t = np.arange(Ns) / fs
    if Nh <= 0: raise ValueError("Number of harmonics (Nh) must be positive.")
    for i, f_stim in enumerate(freqs_ordered_list):
        for h_idx in range(1, Nh + 1):
            f_harmonic = f_stim * h_idx
            if f_harmonic >= fs / 2:
                print(f"Warning: Harmonic {h_idx} of freq {f_stim} ({f_harmonic} Hz) >= Nyquist ({fs/2} Hz).")
            references[i, (h_idx-1)*2, :] = np.sin(2 * np.pi * f_harmonic * t)
            references[i, (h_idx-1)*2 + 1, :] = np.cos(2 * np.pi * f_harmonic * t)
    return torch.tensor(references, dtype=torch.float32)

def multi_reference_lst(X_trial_batch, Y_templates_global):
    batch_size, Nc, Ns_X = X_trial_batch.shape
    Nf, two_Nh, Ns_Y = Y_templates_global.shape

    if Nc != ssvep_config.NUM_EEG_CHANNELS: raise ValueError(f"Input X has {Nc} channels, expected {ssvep_config.NUM_EEG_CHANNELS}.")
    if Ns_X != ssvep_config.SAMPLES_PER_TRIAL_SSVEP: raise ValueError(f"Input X has {Ns_X} samples, expected {ssvep_config.SAMPLES_PER_TRIAL_SSVEP}.")
    
    transformed_X_batch = torch.zeros((batch_size, Nf, two_Nh, Ns_X), device=X_trial_batch.device)
    reg_identity = torch.eye(Nc, device=X_trial_batch.device) * 1e-6

    for i in range(batch_size):
        X_trial = X_trial_batch[i]
        try:
            XXT_inv = torch.linalg.inv(X_trial @ X_trial.transpose(0, 1) + reg_identity)
        except torch.linalg.LinAlgError as e:
            print(f"LinAlgError during MLST inversion for batch item {i}: {e}. Filling with zeros.")
            transformed_X_batch[i] = torch.zeros((Nf, two_Nh, Ns_X), device=X_trial_batch.device)
            continue
        for j in range(Nf):
            Y_j = Y_templates_global[j]
            P_j = Y_j @ X_trial.transpose(0, 1) @ XXT_inv
            transformed_X_batch[i, j] = P_j @ X_trial
    return transformed_X_batch


def demean(x_data, weights=None, inplace=False):
    original_ndim = x_data.ndim
    # original_shape = x_data.shape # Not strictly needed here anymore

    if not inplace:
        x_data = x_data.copy()
    
    if x_data.ndim == 1:
        x_data = x_data[:, np.newaxis] 
        if weights is not None and weights.ndim == 1:
            weights = weights[:, np.newaxis] 

    if x_data.ndim != 2: 
        raise ValueError(f"demean expects 1D or 2D x_data, got {original_ndim}D initially, became {x_data.ndim}D")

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
    
    # Return 2D array as it's processed internally, caller can .flatten() if needed.
    return x_data


def mrdivide(A_matrix, B_matrix):
    try:
        X_T = np.linalg.lstsq(B_matrix.T, A_matrix.T, rcond=None)[0]
        return X_T.T
    except np.linalg.LinAlgError as e:
        print(f"LinAlgError in mrdivide: {e}. Attempting with pseudo-inverse.")
        return np.dot(A_matrix, np.linalg.pinv(B_matrix))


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
    if w_initial is None:
        return np.array([]) 
    w_arr = np.asarray(w_initial)
    if w_arr.ndim == 0: 
        return np.full(x_data_2d.shape, w_arr.item())
    if w_arr.ndim == 1: 
        if w_arr.shape[0] != x_data_2d.shape[0]:
            raise ValueError(f"1D weights array length ({w_arr.shape[0]}) must match data time samples ({x_data_2d.shape[0]}).")
        return w_arr[:, np.newaxis] 
    if w_arr.ndim == 2:
        if w_arr.shape[0] != x_data_2d.shape[0]:
            raise ValueError(f"2D weights time samples ({w_arr.shape[0]}) must match data time samples ({x_data_2d.shape[0]}).")
        if w_arr.shape[1] != 1 and w_arr.shape[1] != x_data_2d.shape[1]:
            raise ValueError(f"2D weights channels ({w_arr.shape[1]}) must be 1 or match data channels ({x_data_2d.shape[1]}).")
        return w_arr 
    raise ValueError(f"Weights have an unsupported ndim: {w_arr.ndim}. Expected None, scalar, 1D, or 2D.")


def regress(x_2d, r_2d, w_prepared=None, pca_eigval_thresh=1e-7, return_mean_val=False):
    n_times, n_chans_x = x_2d.shape
    _n_times_r, n_regs_r = r_2d.shape

    if n_times != _n_times_r:
        raise ValueError(f"Time dimension mismatch: x_2d ({n_times}) vs r_2d ({_n_times_r})")

    x_demeaned_for_reg = np.zeros_like(x_2d)
    original_means_x = np.zeros((1, n_chans_x))

    for i_chan in range(n_chans_x):
        chan_data = x_2d[:, i_chan:i_chan+1] 
        chan_weights = None
        if w_prepared is not None and np.any(w_prepared):
            if w_prepared.shape[1] == n_chans_x:
                chan_weights = w_prepared[:, i_chan:i_chan+1]
            elif w_prepared.shape[1] == 1:
                chan_weights = w_prepared
        
        if chan_weights is not None and np.any(chan_weights) and np.sum(chan_weights) > 1e-9:
            original_means_x[0, i_chan] = np.sum(chan_data * chan_weights) / np.sum(chan_weights)
        else:
            original_means_x[0, i_chan] = np.mean(chan_data) 
        
        x_demeaned_for_reg[:, i_chan:i_chan+1] = demean(chan_data, chan_weights, inplace=False)

    r_demeaned = r_2d - np.mean(r_2d, axis=0, keepdims=True)
    beta_coeffs = np.zeros((n_regs_r, n_chans_x))
    predicted_trend_demeaned = np.zeros_like(x_2d)

    if not np.any(w_prepared): 
        cov_r_demeaned = r_demeaned.T @ r_demeaned
        V_r, _eigvals_r = pca_from_cov(cov_r_demeaned, eigenvalue_threshold=pca_eigval_thresh)
        if V_r.shape[1] > 0:
            r_projected = r_demeaned @ V_r
            beta_pca = np.linalg.lstsq(r_projected, x_demeaned_for_reg, rcond=None)[0]
            beta_coeffs = V_r @ beta_pca
            predicted_trend_demeaned = r_demeaned @ beta_coeffs
    else: 
        for i_chan in range(n_chans_x):
            chan_x_demeaned = x_demeaned_for_reg[:, i_chan:i_chan+1]
            chan_weights = None
            if w_prepared.shape[1] == n_chans_x:
                chan_weights = w_prepared[:, i_chan:i_chan+1]
            elif w_prepared.shape[1] == 1:
                chan_weights = w_prepared
            
            r_demeaned_for_chan = demean(r_2d.copy(), chan_weights) if chan_weights is not None and np.any(chan_weights) else r_demeaned
            r_to_use_for_cov = r_demeaned_for_chan * chan_weights if chan_weights is not None and np.any(chan_weights) else r_demeaned_for_chan
            cov_r_d_c = r_to_use_for_cov.T @ r_to_use_for_cov

            V_r_chan, _eigvals_r_chan = pca_from_cov(cov_r_d_c, eigenvalue_threshold=pca_eigval_thresh)

            if V_r_chan.shape[1] == 0:
                beta_coeffs[:, i_chan] = 0
                # predicted_trend_demeaned[:, i_chan:i_chan+1] = 0 # Already zeros
                continue

            r_projected_chan = r_demeaned_for_chan @ V_r_chan
            
            if chan_weights is not None and np.any(chan_weights) and np.sum(chan_weights) > 1e-9: # Added sum check
                beta_pca_chan = np.linalg.lstsq(r_projected_chan * chan_weights, chan_x_demeaned * chan_weights, rcond=None)[0]
            else:
                beta_pca_chan = np.linalg.lstsq(r_projected_chan, chan_x_demeaned, rcond=None)[0]

            beta_coeffs_chan = V_r_chan @ beta_pca_chan
            beta_coeffs[:, i_chan] = beta_coeffs_chan.flatten()
            predicted_trend_demeaned[:, i_chan:i_chan+1] = r_demeaned_for_chan @ beta_coeffs_chan
            
    predicted_trend_final = predicted_trend_demeaned + original_means_x
    
    if return_mean_val:
        return beta_coeffs, predicted_trend_final, original_means_x
    return beta_coeffs, predicted_trend_final


def detrend(x_input, order, w_initial=None, basis="polynomials", threshold_std=3, n_iterations=4, show_plot=False):
    if threshold_std <= 0 and n_iterations > 1:
        print("Warning: threshold_std is <= 0. Iterative reweighting for outliers will not be effective.")

    original_dims = x_input.shape
    original_dims_ndim = x_input.ndim # DEFINED HERE
    is_3d_input = x_input.ndim == 3
    
    if is_3d_input:
        n_t_orig, n_c_orig, n_tr_orig = x_input.shape
        x_proc = x_input.transpose(0, 2, 1).reshape(n_t_orig * n_tr_orig, n_c_orig, order='F')
    else: 
        x_proc = np.asarray(x_input).copy() 
        if x_proc.ndim == 1: x_proc = x_proc[:,np.newaxis]
    
    n_times, n_channels = x_proc.shape
    current_iter_weights = _check_and_prepare_weights(w_initial, x_proc)
    r_basis_2d = None
    if isinstance(basis, np.ndarray):
        r_basis_2d = np.asarray(basis)
        if r_basis_2d.ndim == 1: r_basis_2d = r_basis_2d[:, np.newaxis]
        if r_basis_2d.shape[0] != n_times:
             if r_basis_2d.shape[1] == n_times and r_basis_2d.ndim==2: r_basis_2d = r_basis_2d.T
             else: raise ValueError(f"Provided basis timepoints ({r_basis_2d.shape[0]}) != data timepoints ({n_times})")
    else:
        time_vector_norm = np.linspace(-1, 1, n_times)
        if basis == "polynomials" or basis is None:
            if order <= 0: raise ValueError("Order for 'polynomials' basis must be > 0.")
            r_basis_2d = np.zeros((n_times, order))
            for i_o, o_val in enumerate(range(1, order + 1)):
                r_basis_2d[:, i_o] = time_vector_norm ** o_val
        elif basis == "sinusoids":
            if order <= 0: raise ValueError("Order for 'sinusoids' basis must be > 0.")
            r_basis_2d = np.zeros((n_times, order * 2))
            for i_o, o_val in enumerate(range(1, order + 1)):
                r_basis_2d[:, 2 * i_o] = np.sin(2 * np.pi * o_val * time_vector_norm / 2)
                r_basis_2d[:, (2 * i_o) + 1] = np.cos(2 * np.pi * o_val * time_vector_norm / 2)
        else:
            raise ValueError(f"Unknown basis type: {basis}")
    
    if r_basis_2d is None or r_basis_2d.shape[1] == 0:
        print("Warning: No valid regressors generated. Detrending will return original data.")
        # Prepare w_initial for consistent return shape if it was provided
        prepared_w_initial = _check_and_prepare_weights(w_initial, x_proc)
        if is_3d_input and np.any(prepared_w_initial):
            if prepared_w_initial.shape[1] == 1: # (N_total, 1)
                 w_reshaped = prepared_w_initial.reshape(n_t_orig, n_tr_orig, order='F') 
                 prepared_w_initial = np.repeat(w_reshaped[:,np.newaxis,:], n_c_orig, axis=1) 
            else: # (N_total, N_c)
                 prepared_w_initial = prepared_w_initial.reshape(n_t_orig, n_tr_orig, n_c_orig, order='F').transpose(0, 2, 1)
        elif np.any(prepared_w_initial): # 2D input
             prepared_w_initial = prepared_w_initial.reshape(original_dims) if prepared_w_initial.shape[1] > 1 else prepared_w_initial.flatten() if original_dims_ndim == 1 else prepared_w_initial

        return x_input, (prepared_w_initial if np.any(prepared_w_initial) else None), r_basis_2d

    estimated_trend = np.zeros_like(x_proc)
    for iteration_num in range(n_iterations):
        _beta_coeffs, estimated_trend = regress(x_proc, r_basis_2d, current_iter_weights, pca_eigval_thresh=1e-7)
        residuals = x_proc - estimated_trend
        if iteration_num == n_iterations - 1 or threshold_std <= 0: 
            break 
        new_outlier_weights = np.ones_like(x_proc)
        for i_chan in range(n_channels):
            chan_residuals = residuals[:, i_chan]
            std_residuals_chan = np.std(chan_residuals) 
            if std_residuals_chan < 1e-9: 
                std_residuals_chan = 1e-9 
            outlier_indices = np.abs(chan_residuals) > threshold_std * std_residuals_chan
            new_outlier_weights[outlier_indices, i_chan] = 0
        if not np.any(current_iter_weights): 
            current_iter_weights = new_outlier_weights
        else: 
            current_iter_weights = np.minimum(current_iter_weights, new_outlier_weights)
    
    detrended_x_proc = x_proc - estimated_trend
    final_output_x = None
    final_output_w = None

    if is_3d_input:
        final_output_x = detrended_x_proc.reshape(n_t_orig, n_tr_orig, n_c_orig, order='F').transpose(0, 2, 1)
        if np.any(current_iter_weights):
            if current_iter_weights.shape[1] == 1:
                 w_reshaped = current_iter_weights.reshape(n_t_orig, n_tr_orig, order='F') 
                 final_output_w = np.repeat(w_reshaped[:,np.newaxis,:], n_c_orig, axis=1) 
            else: 
                 final_output_w = current_iter_weights.reshape(n_t_orig, n_tr_orig, n_c_orig, order='F').transpose(0, 2, 1)
    else: 
        final_output_x = detrended_x_proc.reshape(original_dims)
        if np.any(current_iter_weights):
            if original_dims_ndim == 1 and current_iter_weights.shape[1] == 1: 
                 final_output_w = current_iter_weights.flatten()
            elif current_iter_weights.shape[1] == n_channels : # Ensure comparison with n_channels from x_proc
                 final_output_w = current_iter_weights.reshape(original_dims)
            elif current_iter_weights.shape[1] == 1: 
                 final_output_w = current_iter_weights # Return as (N,1) if original was (N,C) C>1
                 if original_dims_ndim == 1: final_output_w = final_output_w.flatten() # or original_dims.ndim
            else: 
                 final_output_w = current_iter_weights


    if show_plot:
        _plot_detrend_internal(x_proc, detrended_x_proc, current_iter_weights if np.any(current_iter_weights) else None)

    return final_output_x, (final_output_w if np.any(final_output_w) else None), r_basis_2d


def _plot_detrend_internal(x_plot_2d, y_plot_2d, w_plot_2d=None):
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    n_times_plot, n_chans_plot = x_plot_2d.shape
    channels_to_plot_idx = list(range(min(n_chans_plot, 3)))
    f = plt.figure(figsize=(12, len(channels_to_plot_idx) * 2 + 2))
    gs = GridSpec(len(channels_to_plot_idx) + 1, 1, figure=f)
    for plot_idx, chan_idx in enumerate(channels_to_plot_idx):
        ax = f.add_subplot(gs[plot_idx, 0])
        ax.plot(x_plot_2d[:, chan_idx], label=f"Original Ch {chan_idx}", color="C0", alpha=0.7)
        ax.plot(y_plot_2d[:, chan_idx], label=f"Detrended Ch {chan_idx}", color="C1", linestyle='--')
        ax.set_xlim(0, n_times_plot)
        if plot_idx < len(channels_to_plot_idx) -1 : ax.set_xticklabels([])
        ax.set_ylabel(f"Ch {chan_idx}")
        if plot_idx == 0: ax.set_title("Robust detrending")
        ax.legend(fontsize="smaller", loc="upper right")
    ax_w = f.add_subplot(gs[len(channels_to_plot_idx), 0])
    if w_plot_2d is not None and np.any(w_plot_2d):
        weights_to_display = w_plot_2d[:, channels_to_plot_idx] if w_plot_2d.ndim > 1 and w_plot_2d.shape[1] > len(channels_to_plot_idx)-1 else w_plot_2d
        if weights_to_display.ndim == 1 : weights_to_display = weights_to_display[:,np.newaxis] 
        img = ax_w.pcolormesh(weights_to_display.T, cmap="Greys", vmin=0, vmax=1, shading='auto')
    else:
        ax_w.text(0.5, 0.5, "No weights or all weights are 1", ha='center', va='center', transform=ax_w.transAxes)
    ax_w.set_yticks(np.arange(len(channels_to_plot_idx)) + 0.5)
    ax_w.set_yticklabels([f"Ch {idx}" for idx in channels_to_plot_idx])
    ax_w.set_xlim(0, n_times_plot)
    ax_w.set_xlabel("Samples")
    plt.tight_layout()
    plt.show()


def create_masked_weight(x_data_orig_shape, event_indices, tmin_seconds, tmax_seconds, sampling_freq):
    weights = np.ones(x_data_orig_shape, dtype=float) 
    event_indices_arr = np.asarray(event_indices).flatten()
    n_times_total = x_data_orig_shape[0]
    for event_samp in event_indices_arr:
        start_mask_samp = int(event_samp + tmin_seconds * sampling_freq)
        end_mask_samp = int(event_samp + tmax_seconds * sampling_freq + 1) 
        start_mask_samp_clipped = np.clip(start_mask_samp, 0, n_times_total -1)
        end_mask_samp_clipped = np.clip(end_mask_samp, 0, n_times_total)
        if start_mask_samp_clipped < end_mask_samp_clipped:
            if weights.ndim == 2: 
                weights[start_mask_samp_clipped:end_mask_samp_clipped, :] = 0.0
            elif weights.ndim == 3: 
                 weights[start_mask_samp_clipped:end_mask_samp_clipped, :, :] = 0.0
    return weights