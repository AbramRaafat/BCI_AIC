"""_summary_"""

import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

# Import refactored components
from BCI.utils.arg_parser import create_parser, CLIArgs
from BCI.utils.setup import set_seed
from BCI.dataset.preprocessing.signal_processing import generate_sine_cosine_references
from BCI.configs import ssvep_config
from BCI.dataloader.ssvep_dataset import SSVEPDataset
from BCI.models.csdudofn import CSDuDoFN_Complex
from BCI.evaluation.losses import SmoothCrossEntropyLossWeighted
from BCI.executor.trainer import train_epoch_complex, evaluate_epoch_complex, predict

def run_mi_script():
    """Run the MI training script if the task is not SSVEP."""
    from BCI.executor.mi_trainer import run_mi_pretraining
    from BCI.executor.mi_finetune import run_mi_finetuning
    
    print("Running MI training script...")
    run_mi_pretraining()
    print("MI training completed.")
    print("Running MI fine-tuning script...")
    run_mi_finetuning()
    print("MI fine-tuning completed.")

def run(args: CLIArgs):
    """Main execution function driven by command-line arguments."""
    set_seed(args.seed)
    
    # --- Setup Device and Paths ---
    device = torch.device("cuda" if args.device == 'gpu' and torch.cuda.is_available() else "cpu")
    os.makedirs(args.results_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.results_dir, f"{args.exp_name}_best.pth")
    submission_path = os.path.join(args.results_dir, f"{args.exp_name}_submission.csv")
    
    checkpoint_path_for_load = args.cp_path if args.cp_path and os.path.exists(args.cp_path) else checkpoint_path

    print("--- Configuration ---")
    print(f"Experiment Name: {args.exp_name}")
    print(f"Task: {args.task}")
    print(f"Using device: {device}")
    print(f"Results will be saved in: {args.results_dir}")
    print("--------------------")

    if args.task != 'SSVEP':
        run_mi_script()
        return

    y_templates = generate_sine_cosine_references(
        [ssvep_config.SSVEP_FREQS[cls] for cls in ssvep_config.STIMULUS_CLASSES],
        ssvep_config.NUM_HARMONICS, ssvep_config.SAMPLES_PER_TRIAL_SSVEP, ssvep_config.SAMPLING_RATE
    ).to(device)

    model = CSDuDoFN_Complex(
        num_classes=ssvep_config.NUM_STIMULI, 
        Nc=ssvep_config.NUM_EEG_CHANNELS, 
        Ns=ssvep_config.SAMPLES_PER_TRIAL_SSVEP, 
        Nf=ssvep_config.NUM_STIMULI,
        Nh=ssvep_config.NUM_HARMONICS, 
        num_fb_branches=ssvep_config.NUM_FILTER_BANK_BRANCHES,
        f1_filters=ssvep_config.NUM_F1_FILTERS_INITIAL, 
        f2_filters=ssvep_config.NUM_F2_FILTERS_INITIAL,
        fm_filters=ssvep_config.NUM_FM_FILTERS_INITIAL, 
        k_time1=ssvep_config.K_TIME_1, 
        k_time2=ssvep_config.K_TIME_2,
        pooled_time_length=ssvep_config.POOLED_TIME_DIM_MODEL, 
        dropout_conv=ssvep_config.DROPOUT_RATE_CONV_BLOCK,
        dropout_fc=ssvep_config.DROPOUT_RATE_FC
    ).to(device)

    if not args.test:
        criterion = SmoothCrossEntropyLossWeighted(
            smoothing_alpha=ssvep_config.SMOOTHING_ALPHA, class_weights=ssvep_config.CLASS_WEIGHTS_TENSOR
        ).to(device)
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.2, patience=7)

        start_epoch = 0
        if args.resume and os.path.exists(checkpoint_path_for_load):
            print(f"Resuming training from checkpoint: {checkpoint_path_for_load}")
            checkpoint = torch.load(checkpoint_path_for_load, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint.get('epoch', -1) + 1
            print(f"Resuming from epoch {start_epoch}")

        print("\n--- Initializing Datasets for Training ---")
        dataset_params = {
            'base_path': args.data_path, 'stimulus_classes_order': ssvep_config.STIMULUS_CLASSES,
            'filter_bank_bands': ssvep_config.FILTER_BANK_BANDS, 'apply_baseline_correction': args.baseline_correction,
            'apply_amplitude_scaling': args.amplitude_scaling, 'amplitude_scale_divisor': ssvep_config.AMPLITUDE_SCALE_DIVISOR,
            'apply_normalization': args.normalization, 'apply_robust_detrend': args.robust_detrend
        }
        train_dataset = SSVEPDataset(csv_file_name='train.csv', is_train_set=True, apply_augmentation=True,
                                     aug_noise_factor=args.aug_noise, aug_scale_range=ssvep_config.AUG_SCALE_RANGE_CONFIG,
                                     augmentation_multiplier=args.aug_multiplier, **dataset_params)
        val_dataset = SSVEPDataset(csv_file_name='validation.csv', is_train_set=False, apply_augmentation=False, **dataset_params)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
        
        print(f"Training with {len(train_dataset)} effective samples, validating on {len(val_dataset)} samples.")
        print("\n--- Starting Training ---")
        best_val_f1 = 0.0
        for epoch in range(start_epoch, args.epochs):
            # *** THIS IS THE CORRECTED PART ***
            train_l_tot, tr_l1, tr_l2, tr_l3, tr_l4, train_f1 = train_epoch_complex(model, train_loader, criterion, optimizer, device, y_templates)
            val_l_tot, v_l1, v_l2, v_l3, v_l4, val_f1 = evaluate_epoch_complex(model, val_loader, criterion, device, y_templates)
            
            print(f"\nEpoch {epoch+1}/{args.epochs}: LR: {optimizer.param_groups[0]['lr']:.1e}")
            print(f"  Train: TotLoss={train_l_tot:.4f} | F1(L4)={train_f1:.4f} | Losses(1,2,3,4):[{tr_l1:.2f},{tr_l2:.2f},{tr_l3:.2f},{tr_l4:.2f}]")
            print(f"  Valid: TotLoss={val_l_tot:.4f} | F1(L4)={val_f1:.4f} | Losses(1,2,3,4):[{v_l1:.2f},{v_l2:.2f},{v_l3:.2f},{v_l4:.2f}]")
            # *** END OF CORRECTION ***

            scheduler.step(val_f1)
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                torch.save({
                    'epoch': epoch, 'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(), 'val_f1': best_val_f1,
                }, checkpoint_path)
                print(f"----> Saved best model to {checkpoint_path} with Val F1: {best_val_f1:.4f} <----")
    else: # --- TESTING MODE ---
        print("\n--- Starting Testing Phase ---")
        if os.path.exists(checkpoint_path_for_load):
            print(f"Loading best model from {checkpoint_path_for_load}")
            checkpoint = torch.load(checkpoint_path_for_load, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])

            test_dataset_params = {
                'base_path': args.data_path, 'is_test_set': True, 'apply_augmentation': False,
                'stimulus_classes_order': ssvep_config.STIMULUS_CLASSES, 'filter_bank_bands': ssvep_config.FILTER_BANK_BANDS,
                'apply_baseline_correction': args.baseline_correction, 'apply_amplitude_scaling': args.amplitude_scaling,
                'apply_normalization': args.normalization, 'apply_robust_detrend': args.robust_detrend
            }
            test_dataset = SSVEPDataset(csv_file_name='test.csv', **test_dataset_params)
            test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
            
            submission_df = predict(model, test_loader, device, y_templates, test_dataset.label_encoder)
            submission_df.to_csv(submission_path, index=False)
            print(f"\nSubmission file created at '{submission_path}'. Top 5 rows:\n{submission_df.head()}")
        else:
            print(f"ERROR: Model checkpoint not found at '{checkpoint_path_for_load}'. Cannot run test. Please train a model first.")

if __name__ == "__main__":
    # Note: create_parser() now defined in BCI/utils/arg_parser.py
    # and CLIArgs is just a type hint. This should work.
    try:
        args = create_parser()
        run(args)
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()