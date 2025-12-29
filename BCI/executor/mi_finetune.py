import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, cohen_kappa_score
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import pandas as pd

from BCI.configs.mi_config import (
    RANDOM_STATE, FINETUNE_TASK_TYPE, FINETUNE_NUM_CLASSES, 
    FINETUNE_SELECTED_CHANNELS, FINETUNE_TC_AIC3_BASE_PATH, 
    FINETUNE_PREPROCESSING_PARAMS, PRETRAINED_MODEL_FOR_FINETUNING_PATH, 
    BEST_FINETUNED_MODEL_SAVE_PATH, FINETUNE_TRAINING_PARAMS,
    FINETUNE_MODEL_PARAMS, FINETUNE_FREEZE_STRATEGY, get_device
)
from BCI.models.utils.dpl_utils import NormIncreaseLoss, PrototypeLoss
from BCI.dataloader.mi_load_data import load_tc_aic3 
from BCI.models.sst_dpn import SST_DPN
from BCI.models.utils.sst_dpn_utils import set_random_seeds

def run_mi_finetuning():
    set_random_seeds(RANDOM_STATE)
    device = get_device()
    print(f"--- SST-DPN Fine-tuning Script for TC-AIC3 (Device: {device}) ---")
    print(f"Task: {FINETUNE_TASK_TYPE}, Freeze Strategy: '{FINETUNE_FREEZE_STRATEGY}'")

    # --- Load Data ---
    # <<< CHANGE: The 3rd variable is now subject IDs, not trial IDs >>>
    X_train, y_train, train_subject_ids, X_val, y_val, X_test, _, test_ids, sub_map = load_tc_aic3(
        task_type=FINETUNE_TASK_TYPE, base_data_path=FINETUNE_TC_AIC3_BASE_PATH,
        desired_channels=FINETUNE_SELECTED_CHANNELS, preprocessing_params=FINETUNE_PREPROCESSING_PARAMS
    )
    if X_train.shape[0] == 0: raise ValueError("Fine-tuning training data is empty.")

    # --- Data Shape Sanity Checks ---
    if len(X_val.shape) < 3:
        print(f"Warning: Validation data has incorrect shape {X_val.shape}. Treating as empty.")
        X_val = np.empty((0, X_train.shape[1], X_train.shape[2]), dtype=np.float32)
        y_val = np.empty((0,), dtype=np.int64)

    if len(X_test.shape) < 3:
        print(f"Warning: Test data has incorrect shape {X_test.shape}. Treating as empty.")
        X_test = np.empty((0, X_train.shape[1], X_train.shape[2]), dtype=np.float32)
        test_ids = []

    print(f"Data shapes: Train X:{X_train.shape}, Val X:{X_val.shape}, Test X:{X_test.shape}")
    print(f"Number of training trials with subject IDs: {len(train_subject_ids)}")

    # --- Class Weights & Dataloaders ---
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    print(f"Calculated class weights: {class_weights_tensor.cpu().numpy()}")

    train_loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)), batch_size=FINETUNE_TRAINING_PARAMS["batch_size"], shuffle=True)
    train_eval_loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)), batch_size=FINETUNE_TRAINING_PARAMS["batch_size"], shuffle=False)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long)), batch_size=FINETUNE_TRAINING_PARAMS["batch_size"]) if X_val.shape[0] > 0 else None
    test_loader = DataLoader(TensorDataset(torch.tensor(X_test, dtype=torch.float32)), batch_size=FINETUNE_TRAINING_PARAMS["batch_size"]) if X_test.shape[0] > 0 else None

    # --- Model Loading & Adaptation ---
    if not os.path.exists(PRETRAINED_MODEL_FOR_FINETUNING_PATH):
        raise FileNotFoundError(f"Pre-trained model '{PRETRAINED_MODEL_FOR_FINETUNING_PATH}' not found.")
    pretrained_dict = torch.load(PRETRAINED_MODEL_FOR_FINETUNING_PATH, map_location=device)


    print(f"Model Parameters for Fine-tuning: {FINETUNE_MODEL_PARAMS}")
    print("--- HYPERPARAMETERS ---")
    print(f"Random Seed: {RANDOM_STATE}")
    print(f"Task Type: {FINETUNE_TASK_TYPE}")
    print(f"Number of Classes: {FINETUNE_NUM_CLASSES}")
    print(f"Selected Channels: {FINETUNE_SELECTED_CHANNELS}")
    print(f"Learning Rate: {FINETUNE_TRAINING_PARAMS['learning_rate']}")

    # print(f"Random Seed: {cfg.RANDOM_STATE}")
    # print(f"Learning Rate: {args.lr or cfg.FINETUNE_TRAINING_PARAMS['learning_rate']}")
    # print(f"Batch Size: {args.batch_size}")
    # print(f"Epochs: {args.epochs or cfg.FINETUNE_TRAINING_PARAMS['epochs']}")
    # print(f"Weight Decay: {cfg.FINETUNE_TRAINING_PARAMS['weight_decay']}")
    # print("-----------------------")


    model = SST_DPN(
        chans=len(FINETUNE_SELECTED_CHANNELS), samples=X_train.shape[2], 
        num_classes=FINETUNE_NUM_CLASSES, **FINETUNE_MODEL_PARAMS
    ).to(device)

    model_dict = model.state_dict()
    pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict and 'isp' not in k and 'icp' not in k}
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)
    print("Loaded pre-trained encoder weights.")

    # --- Apply Freezing Strategy ---
    if FINETUNE_FREEZE_STRATEGY == 'full':
        print("Freezing strategy: FULL. Freezing all encoder parameters.")
        for param in model.encoder.parameters():
            param.requires_grad = False
    elif FINETUNE_FREEZE_STRATEGY == 'partial':
        print("Freezing strategy: PARTIAL. Freezing encoder weights, keeping BatchNorm trainable.")
        for name, param in model.encoder.named_parameters():
            if 'bn' not in name.lower() and 'batchnorm' not in name.lower():
                param.requires_grad = False
    else:
        print("Freezing strategy: NONE. All model parameters are trainable.")

    # --- Loss & Optimizer ---
    criterion_cls = nn.CrossEntropyLoss(weight=class_weights_tensor).to(device)
    loss_pl = PrototypeLoss().to(device)
    loss_icp_reg = NormIncreaseLoss().to(device)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), 
                                lr=FINETUNE_TRAINING_PARAMS["learning_rate"], 
                                weight_decay=FINETUNE_TRAINING_PARAMS["weight_decay"])

    def validate(loader, criterion):
        model.eval()
        all_labels, all_preds, total_loss = [], [], 0.0
        with torch.no_grad():
            for X_batch, y_batch in loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                total_loss += loss.item() * X_batch.size(0)
                _, predicted = torch.max(outputs, 1)
                all_labels.extend(y_batch.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())
        if not all_labels: return 0.0, 0.0, 0.0
        avg_loss = total_loss / len(all_labels)
        f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
        kappa = cohen_kappa_score(all_labels, all_preds)
        return avg_loss, f1, kappa

    # <<< CHANGE: Simplified function signature to take subject IDs directly >>>
    def evaluate_per_subject_f1(model, loader, subject_ids_for_trials, device):
        model.eval()
        all_labels, all_preds = [], []
        with torch.no_grad():
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(device)
                outputs = model(X_batch)
                _, predicted = torch.max(outputs, 1)
                all_labels.extend(y_batch.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())
        
        if not all_labels or len(subject_ids_for_trials) != len(all_labels):
            print(f"Warning: Mismatch between subject_ids ({len(subject_ids_for_trials)}) and labels ({len(all_labels)}). Skipping per-subject F1.")
            return {}
        
        results_df = pd.DataFrame({'subject': subject_ids_for_trials, 'true': all_labels, 'pred': all_preds})
        subject_scores = {subject: f1_score(group['true'], group['pred'], average='weighted', zero_division=0) for subject, group in results_df.groupby('subject')}
        return subject_scores

    # --- Training Loop ---
    best_val_f1 = -1.0
    epochs_no_improve = 0
    print("\n--- Starting Fine-tuning ---")
    for epoch in range(FINETUNE_TRAINING_PARAMS["epochs"]):
        model.train()
        total_train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            features = model.get_features()
            cls_loss = criterion_cls(outputs, y_batch)
            proto_loss = loss_pl(features, model.icp, y_batch)
            icp_reg_loss = loss_icp_reg(model.icp)
            total_loss = (cls_loss + FINETUNE_TRAINING_PARAMS["dpl_proto_loss_weight"] * proto_loss + FINETUNE_TRAINING_PARAMS["dpl_icp_reg_loss_weight"] * icp_reg_loss)
            total_loss.backward()
            optimizer.step()
            total_train_loss += total_loss.item() * X_batch.size(0)
        
        avg_train_loss = total_train_loss / len(train_loader.dataset)
        if val_loader:
            val_loss, val_f1, val_kappa = validate(val_loader, criterion_cls)
            print(f"Epoch {epoch+1}/{FINETUNE_TRAINING_PARAMS['epochs']} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f}, Val F1: {val_f1:.4f}, Val Kap: {val_kappa:.4f}")
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                epochs_no_improve = 0
                torch.save(model.state_dict(), BEST_FINETUNED_MODEL_SAVE_PATH)
                print(f"  -> New best Val F1: {val_f1:.4f}. Model saved.")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= FINETUNE_TRAINING_PARAMS["patience"]:
                    print("  Early stopping triggered.")
                    break
        else:
            print(f"Epoch {epoch+1}/{FINETUNE_TRAINING_PARAMS['epochs']} | Train Loss: {avg_train_loss:.4f}")
            torch.save(model.state_dict(), BEST_FINETUNED_MODEL_SAVE_PATH)

    # --- Final Per-Subject Performance Analysis on Training Set ---
    print("\n--- Final Per-Subject Performance Analysis ---")
    if os.path.exists(BEST_FINETUNED_MODEL_SAVE_PATH):
        model.load_state_dict(torch.load(BEST_FINETUNED_MODEL_SAVE_PATH, map_location=device))
        print(f"Loaded best model from {BEST_FINETUNED_MODEL_SAVE_PATH} for evaluation.")
        
        subject_f1_scores = evaluate_per_subject_f1(model, train_eval_loader, train_subject_ids, device)
        if subject_f1_scores:
            sorted_scores = sorted(subject_f1_scores.items(), key=lambda item: item[1])
            print("\n--- Per-subject F1 Scores on Training Data (Worst to Best) ---")
            for subject, score in sorted_scores:
                print(f"  Subject {subject}: F1 = {score:.4f}")
    else:
        print("Skipping final per-subject evaluation as no best model was saved.")

    # --- Prediction on Test Set ---
    print("\n--- Generating Predictions on Test Set ---")
    if os.path.exists(BEST_FINETUNED_MODEL_SAVE_PATH):
        if test_loader:
            model.eval()
            all_preds = []
            with torch.no_grad():
                for X_batch_test in test_loader:
                    outputs = model(X_batch_test[0].to(device))
                    _, predicted = torch.max(outputs, 1)
                    all_preds.extend(predicted.cpu().numpy())
            
            pred_labels = [sub_map[p] for p in all_preds if p in sub_map]
            submission_df = pd.DataFrame({'id': test_ids, 'label': pred_labels})
            submission_path = f"submission_{FINETUNE_TASK_TYPE}.csv"
            submission_df.to_csv(submission_path, index=False)
            print(f"Submission file saved to: {submission_path}")
            print(submission_df.head())
        else:
            print("No test data found, skipping prediction.")
    else:
        print("Warning: No best model found. Skipping prediction.")
