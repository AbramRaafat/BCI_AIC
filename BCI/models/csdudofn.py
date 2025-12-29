import torch
import torch.nn as nn

from BCI.configs import ssvep_config 
from BCI.utils.setup import set_seed


class ConvBlock(nn.Module):
    """A generic convolutional block as per Figure 2 structure."""
    def __init__(self, in_channels, out_channels, spatial_kernel_size,
                 time_kernel_size_1, time_kernel_size_2, dropout_rate): # Added dropout_rate argument
        super().__init__()
        self.conv_spatial = nn.Conv2d(in_channels, out_channels,
                                      kernel_size=(spatial_kernel_size, 1),
                                      padding='valid')
        self.bn_spatial = nn.BatchNorm2d(out_channels)
        self.act_spatial = nn.ReLU()

        self.conv_temporal1 = nn.Conv2d(out_channels, out_channels,
                                        kernel_size=(1, time_kernel_size_2),
                                        padding='same')
        self.bn_temporal1 = nn.BatchNorm2d(out_channels)
        self.act_temporal1 = nn.ReLU()

        self.conv_temporal2 = nn.Conv2d(out_channels, out_channels,
                                        kernel_size=(1, time_kernel_size_1),
                                        padding='same')
        self.bn_temporal2 = nn.BatchNorm2d(out_channels)
        self.act_temporal2 = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate) # Use passed dropout_rate (DROPOUT_RATE_CONV_BLOCK)

    def forward(self, x):
        x = self.act_spatial(self.bn_spatial(self.conv_spatial(x)))
        x = self.act_temporal1(self.bn_temporal1(self.conv_temporal1(x)))
        x = self.act_temporal2(self.bn_temporal2(self.conv_temporal2(x)))
        x = self.dropout(x)
        return x


class CSDuDoFN_Complex(nn.Module):
    def __init__(self, num_classes, Nc, Ns, Nf, Nh,
                 num_fb_branches,
                 f1_filters, f2_filters, fm_filters, # These are simplified filter counts from Cell 1
                 k_time1, k_time2,
                 pooled_time_length, # This is simplified pooled_time_length from Cell 1
                 dropout_conv, dropout_fc): # New dropout rate parameters from Cell 1
        super().__init__()
        self.num_classes = num_classes
        # self.Ns = Ns # Not strictly needed if pooled_time_length is used for FC input size
        # self.pooled_time_length = pooled_time_length # Not strictly needed here if passed to FC directly

        # --- F1 Branch (Original EEG) ---
        self.f1_conv_block = ConvBlock(in_channels=num_fb_branches,
                                       out_channels=f1_filters,
                                       spatial_kernel_size=Nc,
                                       time_kernel_size_1=k_time1,
                                       time_kernel_size_2=k_time2,
                                       dropout_rate=dropout_conv) # Pass configured conv dropout
        self.f1_pool = nn.AdaptiveAvgPool2d((1, pooled_time_length))
        self.f1_dropout_fc = nn.Dropout(dropout_fc) # New Dropout layer for FC input
        self.f1_fc = nn.Linear(f1_filters * 1 * pooled_time_length, num_classes)

        # --- F2 Branch (MLST Transformed) ---
        self.f2_conv_block = ConvBlock(in_channels=Nf,
                                       out_channels=f2_filters,
                                       spatial_kernel_size=(2*Nh),
                                       time_kernel_size_1=k_time1,
                                       time_kernel_size_2=k_time2,
                                       dropout_rate=dropout_conv) # Pass configured conv dropout
        self.f2_pool = nn.AdaptiveAvgPool2d((1, pooled_time_length))
        self.f2_dropout_fc = nn.Dropout(dropout_fc) # New Dropout layer for FC input
        self.f2_fc = nn.Linear(f2_filters * 1 * pooled_time_length, num_classes)

        # --- Fm Branch (Fused) ---
        self.fm_conv_block = ConvBlock(in_channels=f1_filters + f2_filters,
                                       out_channels=fm_filters,
                                       spatial_kernel_size=1, # Spatial dim is 1 after F1/F2 conv_spatial
                                       time_kernel_size_1=k_time1,
                                       time_kernel_size_2=k_time2,
                                       dropout_rate=dropout_conv) # Pass configured conv dropout
        self.fm_pool = nn.AdaptiveAvgPool2d((1, pooled_time_length))
        self.fm_dropout_fc = nn.Dropout(dropout_fc) # New Dropout layer for FC input
        self.fm_fc = nn.Linear(fm_filters * 1 * pooled_time_length, num_classes)

        print(f"CSDuDoFN_Complex using Nc={Nc} for F1 spatial kernel.")
        print(f"FC layer input features (after pooling to {pooled_time_length}): "
              f"F1: {f1_filters*pooled_time_length}, "
              f"F2: {f2_filters*pooled_time_length}, "
              f"Fm: {fm_filters*pooled_time_length}")
        print(f"Dropout rates: ConvBlock={dropout_conv}, Before FC={dropout_fc}")


    def forward(self, x_f1_input, x_f2_input):
        # F1 Branch
        f1_feat_conv = self.f1_conv_block(x_f1_input)
        f1_feat_pooled = self.f1_pool(f1_feat_conv)
        f1_flat = self.f1_dropout_fc(f1_feat_pooled.reshape(f1_feat_pooled.size(0), -1)) # Apply FC dropout
        out_loss1 = self.f1_fc(f1_flat)

        # F2 Branch
        f2_feat_conv = self.f2_conv_block(x_f2_input)
        f2_feat_pooled = self.f2_pool(f2_feat_conv)
        f2_flat = self.f2_dropout_fc(f2_feat_pooled.reshape(f2_feat_pooled.size(0), -1)) # Apply FC dropout
        out_loss2 = self.f2_fc(f2_flat)

        # Fm Branch
        fused_features_for_fm = torch.cat((f1_feat_conv, f2_feat_conv), dim=1)
        fm_feat_conv = self.fm_conv_block(fused_features_for_fm)
        fm_feat_pooled = self.fm_pool(fm_feat_conv)
        fm_flat = self.fm_dropout_fc(fm_feat_pooled.reshape(fm_feat_pooled.size(0), -1)) # Apply FC dropout
        out_loss3 = self.fm_fc(fm_flat)

        out_loss4 = out_loss1 + out_loss2 + out_loss3
        return out_loss1, out_loss2, out_loss3, out_loss4

print("CSDuDoFN_Complex model class defined (with pooling and configurable dropout rates).")

# --- Test the model instantiation (optional, uses global configs from Cell 1) ---
if __name__ == '__main__':
    print("\n--- Testing CSDuDoFN_Complex Instantiation (with new configs) ---")
    try:
        set_seed(ssvep_config.SEED)
        model = CSDuDoFN_Complex(
            num_classes=ssvep_config.NUM_STIMULI,
            Nc=ssvep_config.NUM_EEG_CHANNELS, # Will be 8
            Ns=ssvep_config.SAMPLES_PER_TRIAL_SSVEP,
            Nf=ssvep_config.NUM_STIMULI,
            Nh=ssvep_config.NUM_HARMONICS,
            num_fb_branches=ssvep_config.NUM_FILTER_BANK_BRANCHES,
            f1_filters=ssvep_config.NUM_F1_FILTERS_INITIAL, # Simplified
            f2_filters=ssvep_config.NUM_F2_FILTERS_INITIAL, # Simplified
            fm_filters=ssvep_config.NUM_FM_FILTERS_INITIAL, # Simplified
            k_time1=ssvep_config.K_TIME_1,
            k_time2=ssvep_config.K_TIME_2,
            pooled_time_length=ssvep_config.POOLED_TIME_DIM_MODEL, # Simplified
            dropout_conv=ssvep_config.DROPOUT_RATE_CONV_BLOCK, # New
            dropout_fc=ssvep_config.DROPOUT_RATE_FC            # New
        ).to(ssvep_config.DEVICE)
        print("Model instantiated successfully.")

        # Dummy input using current NUM_EEG_CHANNELS (8)
        dummy_x_f1 = torch.randn(ssvep_config.BATCH_SIZE, ssvep_config.NUM_FILTER_BANK_BRANCHES, ssvep_config.NUM_EEG_CHANNELS, ssvep_config.SAMPLES_PER_TRIAL_SSVEP).to(ssvep_config.DEVICE)
        dummy_x_f2 = torch.randn(ssvep_config.BATCH_SIZE, ssvep_config.NUM_STIMULI, 2 * ssvep_config.NUM_HARMONICS, ssvep_config.SAMPLES_PER_TRIAL_SSVEP).to(ssvep_config.DEVICE)

        l1, l2, l3, l4 = model(dummy_x_f1, dummy_x_f2)
        print(f"Output shapes: Loss1: {l1.shape}, Loss2: {l2.shape}, Loss3: {l3.shape}, Loss4: {l4.shape}")
        
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total trainable parameters: {total_params}") 

    except Exception as e:
        print(f"Error during CSDuDoFN_Complex instantiation or test: {e}")
        import traceback
        traceback.print_exc()
    print("--- End of CSDuDoFN_Complex Test ---")
   