import os
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, cohen_kappa_score
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

from BCI.configs.mi_config import (
    USE_CUDA, RANDOM_STATE,
    PRETRAIN_DATASET_ID, PRETRAIN_SUBJECT_ID, PRETRAIN_NUM_CLASSES,
    PRETRAIN_MODEL_PARAMS, PRETRAIN_PREPROCESSING_PARAMS, PRETRAIN_TRAINING_PARAMS,
    get_device
)
from BCI.models.utils.dpl_utils import NormIncreaseLoss, PrototypeLoss
from BCI.dataset.preprocessing.mi_preprocessing import load_bcic 
from BCI.models.sst_dpn import SST_DPN
from BCI.models.utils.sst_dpn_utils import set_random_seeds

def run_mi_pretraining():
    set_random_seeds(RANDOM_STATE)
    device = get_device()
    print(f"--- SST-DPN Pre-training on BCIC IV 2b (Using Device: {device}) ---")
    print(f"Saving best model based on Validation Kappa Score.")

    # --- Load Data ---
    X, y, X_test, y_test = load_bcic(PRETRAIN_DATASET_ID, PRETRAIN_SUBJECT_ID, PRETRAIN_PREPROCESSING_PARAMS)
    if X.shape[0] == 0: raise ValueError("Pre-training data is empty.")
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

    # --- Dataloaders ---
    train_loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)), batch_size=PRETRAIN_TRAINING_PARAMS["batch_size"], shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long)), batch_size=PRETRAIN_TRAINING_PARAMS["batch_size"])
    test_loader = DataLoader(TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long)), batch_size=PRETRAIN_TRAINING_PARAMS["batch_size"]) if X_test.shape[0] > 0 else None

    # --- Model, Loss, Optimizer ---
    model = SST_DPN(
        chans=X.shape[1], samples=X.shape[2], num_classes=PRETRAIN_NUM_CLASSES,
        F1=PRETRAIN_MODEL_PARAMS["F1"], F2=PRETRAIN_MODEL_PARAMS["F2"], 
        time_kernel1=PRETRAIN_MODEL_PARAMS["time_kernel1"], pool_kernels=PRETRAIN_MODEL_PARAMS["pool_kernels"],
        encoder_dropout_rate=PRETRAIN_MODEL_PARAMS["encoder_dropout_rate"]
    ).to(device)

    criterion_cls = nn.CrossEntropyLoss().to(device)
    loss_pl = PrototypeLoss().to(device)
    loss_icp_reg = NormIncreaseLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=PRETRAIN_TRAINING_PARAMS["learning_rate"], weight_decay=PRETRAIN_TRAINING_PARAMS["weight_decay"])

    def validate(loader):
        model.eval()
        all_labels, all_preds = [], []
        with torch.no_grad():
            for X_batch, y_batch in loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                _, predicted = torch.max(outputs, 1)
                all_labels.extend(y_batch.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())
        acc = accuracy_score(all_labels, all_preds)
        kappa = cohen_kappa_score(all_labels, all_preds)
        return acc, kappa

    # --- Pre-training Phase 1 (Train/Val Split) ---
    print("\n--- Starting Pre-training Phase 1 ---")
    best_val_kappa = -1.0
    epochs_no_improve = 0
    best_model_path = "best_model_phase1_kappa.pth"

    for epoch in range(PRETRAIN_TRAINING_PARAMS["n1_epochs"]):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            features = model.get_features()
            cls_loss = criterion_cls(outputs, y_batch)
            proto_loss = loss_pl(features, model.icp, y_batch)
            icp_reg_loss = loss_icp_reg(model.icp)
            total_loss = (cls_loss + PRETRAIN_TRAINING_PARAMS["dpl_proto_loss_weight"] * proto_loss + PRETRAIN_TRAINING_PARAMS["dpl_icp_reg_loss_weight"] * icp_reg_loss)
            total_loss.backward()
            optimizer.step()
        
        val_acc, val_kappa = validate(val_loader)
        print(f"P1 Epoch {epoch+1}/{PRETRAIN_TRAINING_PARAMS['n1_epochs']} | Val Acc: {val_acc:.4f}, Val Kappa: {val_kappa:.4f}")

        if val_kappa > best_val_kappa:
            best_val_kappa = val_kappa
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"  New best Val Kappa: {val_kappa:.4f}. Model saved to {best_model_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PRETRAIN_TRAINING_PARAMS["ne_patience"]:
                print(f"  Early stopping triggered after {PRETRAIN_TRAINING_PARAMS['ne_patience']} epochs.")
                break

    # --- Pre-training Phase 2 (Full Data) ---
    print(f"\n--- Starting Pre-training Phase 2 (Full Data) ---")
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        print(f"Loaded best model from Phase 1 (Kappa: {best_val_kappa:.4f}).")

    full_train_loader = DataLoader(TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)), batch_size=PRETRAIN_TRAINING_PARAMS["batch_size"], shuffle=True)
    for epoch in range(PRETRAIN_TRAINING_PARAMS["n2_epochs"]):
        model.train()
        for X_batch, y_batch in full_train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            features = model.get_features()
            cls_loss = criterion_cls(outputs, y_batch)
            proto_loss = loss_pl(features, model.icp, y_batch)
            icp_reg_loss = loss_icp_reg(model.icp)
            total_loss = (cls_loss + PRETRAIN_TRAINING_PARAMS["dpl_proto_loss_weight"] * proto_loss + PRETRAIN_TRAINING_PARAMS["dpl_icp_reg_loss_weight"] * icp_reg_loss)
            total_loss.backward()
            optimizer.step()
        print(f"P2 Epoch {epoch+1}/{PRETRAIN_TRAINING_PARAMS['n2_epochs']}")

    # --- Final Evaluation ---
    if test_loader:
        test_acc, test_kappa = validate(test_loader)
        print(f"\nFinal BCIC Test Set Performance: Acc: {test_acc:.4f}, Kappa: {test_kappa:.4f}")

    print(f"\nPre-training finished. Best model saved at: {best_model_path}")
