import numpy as np
from scipy.signal import butter, sosfiltfilt, iirnotch

from BCI.configs import ssvep_config

def bandpass_filter(data, lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    if low <= 0 or high >= 1:
        raise ValueError(f"Bandpass freqs out of valid range: low={low*nyq}, high={high*nyq} for Nyquist={nyq}")
    sos = butter(order, [low, high], analog=False, btype='band', output='sos')
    y = sosfiltfilt(sos, data, axis=-1)
    return y

def notch_filter(data, notch_freq, fs, quality_factor=30):
    nyq = 0.5 * fs
    freq = notch_freq / nyq
    if freq <=0 or freq >=1:
        raise ValueError(f"Notch freq out of valid range: {notch_freq} for Nyquist={nyq}")
    b, a = iirnotch(freq, quality_factor)
    y = sosfiltfilt(np.array([b,a]).reshape(1,-1), data, axis=-1)
    return y