import torch
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import f1_score

from BCI.dataset.preprocessing.signal_processing import multi_reference_lst


def train_epoch_complex(model, dataloader, criterion, optimizer, device, Y_templates_global):
    model.train()
    running_loss_total = 0.0
    running_loss_1, running_loss_2, running_loss_3, running_loss_4 = 0.0, 0.0, 0.0, 0.0

    all_preds_final = []
    all_labels = []


    for batch_data in tqdm(dataloader, desc="Training"):
        if len(batch_data) == 4: 
            x_fb_batch, x_orig_for_mlst_batch, labels_batch, _ = batch_data
        else:
            x_fb_batch, x_orig_for_mlst_batch, labels_batch = batch_data


        x_fb_batch = x_fb_batch.to(device)
        x_orig_for_mlst_batch = x_orig_for_mlst_batch.to(device)
        labels_batch = labels_batch.to(device)

        with torch.no_grad():
            x_f2_input_batch = multi_reference_lst(x_orig_for_mlst_batch, Y_templates_global)

        optimizer.zero_grad()
        out_l1, out_l2, out_l3, out_l4 = model(x_fb_batch, x_f2_input_batch)

        loss1 = criterion(out_l1, labels_batch)
        loss2 = criterion(out_l2, labels_batch)
        loss3 = criterion(out_l3, labels_batch)
        loss4 = criterion(out_l4, labels_batch)
        total_loss = loss1 + loss2 + loss3 + loss4

        total_loss.backward()
        optimizer.step()

        running_loss_total += total_loss.item() * x_fb_batch.size(0)
        running_loss_1 += loss1.item() * x_fb_batch.size(0)
        running_loss_2 += loss2.item() * x_fb_batch.size(0)
        running_loss_3 += loss3.item() * x_fb_batch.size(0)
        running_loss_4 += loss4.item() * x_fb_batch.size(0)

        _, preds = torch.max(out_l4, 1)
        all_preds_final.extend(preds.cpu().numpy())
        all_labels.extend(labels_batch.cpu().numpy())

    epoch_loss_total = running_loss_total / len(dataloader.dataset)
    epoch_loss_1 = running_loss_1 / len(dataloader.dataset)
    epoch_loss_2 = running_loss_2 / len(dataloader.dataset)
    epoch_loss_3 = running_loss_3 / len(dataloader.dataset)
    epoch_loss_4 = running_loss_4 / len(dataloader.dataset)
    epoch_f1_final = f1_score(all_labels, all_preds_final, average='macro', zero_division=0)
    return (epoch_loss_total, epoch_loss_1, epoch_loss_2, epoch_loss_3, epoch_loss_4, epoch_f1_final)


def evaluate_epoch_complex(model, dataloader, criterion, device, Y_templates_global):
    model.eval()
    running_loss_total = 0.0
    running_loss_1, running_loss_2, running_loss_3, running_loss_4 = 0.0, 0.0, 0.0, 0.0
    all_preds_final = []
    all_labels = []

    with torch.no_grad():
        for batch_data in tqdm(dataloader, desc="Evaluating"):
            if len(batch_data) == 4:
                x_fb_batch, x_orig_for_mlst_batch, labels_batch, _ = batch_data
            else:
                x_fb_batch, x_orig_for_mlst_batch, labels_batch = batch_data

            x_fb_batch = x_fb_batch.to(device)
            x_orig_for_mlst_batch = x_orig_for_mlst_batch.to(device)
            labels_batch = labels_batch.to(device)

            x_f2_input_batch = multi_reference_lst(x_orig_for_mlst_batch, Y_templates_global)
            out_l1, out_l2, out_l3, out_l4 = model(x_fb_batch, x_f2_input_batch)

            loss1 = criterion(out_l1, labels_batch)
            loss2 = criterion(out_l2, labels_batch)
            loss3 = criterion(out_l3, labels_batch)
            loss4 = criterion(out_l4, labels_batch)
            total_loss = loss1 + loss2 + loss3 + loss4

            running_loss_total += total_loss.item() * x_fb_batch.size(0)
            running_loss_1 += loss1.item() * x_fb_batch.size(0)
            running_loss_2 += loss2.item() * x_fb_batch.size(0)
            running_loss_3 += loss3.item() * x_fb_batch.size(0)
            running_loss_4 += loss4.item() * x_fb_batch.size(0)

            _, preds = torch.max(out_l4, 1)
            all_preds_final.extend(preds.cpu().numpy())
            all_labels.extend(labels_batch.cpu().numpy())

    epoch_loss_total = running_loss_total / len(dataloader.dataset)
    epoch_loss_1 = running_loss_1 / len(dataloader.dataset)
    epoch_loss_2 = running_loss_2 / len(dataloader.dataset)
    epoch_loss_3 = running_loss_3 / len(dataloader.dataset)
    epoch_loss_4 = running_loss_4 / len(dataloader.dataset)
    epoch_f1_final = f1_score(all_labels, all_preds_final, average='macro', zero_division=0)
    return (epoch_loss_total, epoch_loss_1, epoch_loss_2, epoch_loss_3, epoch_loss_4, epoch_f1_final)

def predict(model, dataloader, device, y_templates, label_encoder):
    model.eval()
    all_preds_decoded, all_ids = [], []
    with torch.no_grad():
        for x_fb, x_mlst_orig, _, ids_b in tqdm(dataloader, desc="Testing"):
            x_fb, x_mlst_orig = x_fb.to(device), x_mlst_orig.to(device)
            
            x_f2_in = multi_reference_lst(x_mlst_orig, y_templates)
            
            _, _, _, o4 = model(x_fb, x_f2_in)
            
            _, preds_idx = torch.max(o4, 1)
            
            decoded_preds = label_encoder.inverse_transform(preds_idx.cpu().numpy())
            all_preds_decoded.extend(decoded_preds)
            all_ids.extend(ids_b.cpu().numpy())
    
    submission_df = pd.DataFrame({'id': all_ids, 'label': all_preds_decoded})
    submission_df['id'] = submission_df['id'].astype(int)
    return submission_df