import os
from typing import Dict, List
import numpy as np
import pandas as pd

from BCI.dataset.preprocessing.mi_preprocessing import per_channel_zscore, per_trial_zscore, _process_session_data_tc_aic3

def load_tc_aic3(task_type: str, base_data_path: str, desired_channels: List[str], preprocessing_params: Dict):
    print(f"Loading TC-AIC3 dataset for task: {task_type}")
    train_df = pd.read_csv(os.path.join(base_data_path, 'train.csv'))
    val_df = pd.read_csv(os.path.join(base_data_path, 'validation.csv'))
    test_df = pd.read_csv(os.path.join(base_data_path, 'test.csv'))

    exclude_subject_integers = preprocessing_params.get('exclude_subjects', [])
    if exclude_subject_integers:
        exclude_subject_strings = [f'S{i}' for i in exclude_subject_integers]
        print(f"Excluding subjects based on config: {exclude_subject_strings}")
        
        initial_train_rows = len(train_df)
        train_df = train_df[~train_df['subject_id'].isin(exclude_subject_strings)]
        print(f"Train: Removed {initial_train_rows - len(train_df)} rows for {len(exclude_subject_strings)} subjects.")
        
        initial_val_rows = len(val_df)
        val_df = val_df[~val_df['subject_id'].isin(exclude_subject_strings)]
        if initial_val_rows > len(val_df):
            print(f"Validation: Removed {initial_val_rows - len(val_df)} rows.")

        initial_test_rows = len(test_df)
        test_df = test_df[~test_df['subject_id'].isin(exclude_subject_strings)]
        if initial_test_rows > len(test_df):
             print(f"Test: Removed {initial_test_rows - len(test_df)} rows.")

    train_df['split'], val_df['split'], test_df['split'] = 'train', 'validation', 'test'
    if 'label' not in test_df.columns: test_df['label'] = np.nan
    df_map = {'train': train_df, 'validation': val_df, 'test': test_df}
    combined = pd.concat(df_map.values(), ignore_index=True)
    combined = combined[combined['task'] == task_type].reset_index(drop=True)

    all_X, all_y, all_ids = [], [], []
    for name, group in combined.groupby(['task', 'split', 'subject_id', 'trial_session']):
        task, split, sub_id, sess = name
        eeg_path = os.path.join(base_data_path, task, split, sub_id, str(sess), 'EEGdata.csv')
        if not os.path.exists(eeg_path): continue
        eeg_df = pd.read_csv(eeg_path)
        X_s, y_s, ids_s = _process_session_data_tc_aic3(group, eeg_df, desired_channels, preprocessing_params, f"{task}/{split}/{sub_id}/{sess}")
        all_X.extend(X_s); all_y.extend(y_s); all_ids.extend(ids_s)

    all_X_np = np.array(all_X, dtype=np.float32) if all_X else np.empty((0, len(desired_channels), 0), dtype=np.float32)
    all_y_np = np.array(all_y, dtype=np.int64) if all_y else np.empty((0,), dtype=np.int64)
    proc_info = pd.DataFrame({'id': all_ids, 'proc_idx': range(len(all_ids))})
    
    X_sets, y_sets, id_sets, subject_id_sets = {}, {}, {}, {}
    for split_name in ['train', 'validation', 'test']:
        df_split = df_map.get(split_name)
        if df_split is None: continue
        df_split_task = df_split[df_split['task'] == task_type]
        if df_split_task.empty:
            id_sets[split_name] = np.array([]); X_sets[split_name] = np.array([])
            y_sets[split_name] = np.array([]); subject_id_sets[split_name] = np.array([])
            continue
            
        merged = df_split_task.merge(proc_info, on='id', how='left').dropna(subset=['proc_idx'])
        merged_sorted = merged.sort_values(by='id')
        indices = merged_sorted['proc_idx'].astype(int).values
        X_sets[split_name] = all_X_np[indices] if len(indices) > 0 else np.array([])
        y_sets[split_name] = all_y_np[indices] if len(indices) > 0 else np.array([])
        id_sets[split_name] = merged_sorted['id'].values
        subject_id_sets[split_name] = merged_sorted['subject_id'].values

    if preprocessing_params.get("apply_per_channel_zscore", False):
        print("TC-AIC3: Applying per-channel Z-scoring.")
        X_sets['train'], X_sets['validation'], X_sets['test'] = per_channel_zscore(X_sets['train'], X_sets['validation'], X_sets['test'])
    if preprocessing_params.get("apply_per_trial_zscore", False):
        print("TC-AIC3: Applying per-trial Z-scoring.")
        for split in ['train', 'validation', 'test']:
            X_sets[split] = per_trial_zscore(X_sets[split])

    label_map = {'Left': 0, 'Right': 1} if task_type == 'MI' else {'Left': 0, 'Right': 1, 'Forward': 2, 'Backward': 3}
    
    return (X_sets.get('train', np.array([])), y_sets.get('train', np.array([])), subject_id_sets.get('train', np.array([])),
            X_sets.get('validation', np.array([])), y_sets.get('validation', np.array([])),
            X_sets.get('test', np.array([])), y_sets.get('test', np.array([])),
            id_sets.get('test', np.array([])), {v: k for k, v in label_map.items()})
