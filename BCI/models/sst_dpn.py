import math
import torch

from BCI.models.utils.sst_dpn_utils import SSA, LightweightConv1d, Mixer1D

from torch import nn
import torch.nn.functional as F


try:
    from BCI.configs.mi_config import PRETRAIN_MODEL_PARAMS as MODEL_DEFAULTS
    DEFAULT_F1 = MODEL_DEFAULTS.get("F1", 9)
    DEFAULT_F2 = MODEL_DEFAULTS.get("F2", 48)
    DEFAULT_TIME_KERNEL1 = MODEL_DEFAULTS.get("time_kernel1", 75)
    DEFAULT_POOL_KERNELS = MODEL_DEFAULTS.get("pool_kernels", [50, 100, 200])
    DEFAULT_ENCODER_DROPOUT = MODEL_DEFAULTS.get("encoder_dropout_rate", 0.25)
except ImportError:
    print("Warning: configs.mi_config.py not found. Using hardcoded defaults in model.py.")
    DEFAULT_F1 = 9
    DEFAULT_F2 = 48
    DEFAULT_TIME_KERNEL1 = 75
    DEFAULT_POOL_KERNELS = [50, 100, 200]
    DEFAULT_ENCODER_DROPOUT = 0.25

class Efficient_Encoder(nn.Module):
    def __init__(
        self,
        samples, 
        chans,   
        F1=DEFAULT_F1,
        F2=DEFAULT_F2,   
        time_kernel1=DEFAULT_TIME_KERNEL1,
        pool_kernels=None,
        dropout_rate=DEFAULT_ENCODER_DROPOUT,
    ):
        super().__init__()
        self.samples_init = samples 
        self.chans_init = chans   
        self.F1_init = F1
        self.F2_init = F2
        self.time_kernel1_init = time_kernel1
        self.pool_kernels_init = pool_kernels if pool_kernels is not None else DEFAULT_POOL_KERNELS
        self.dropout_rate_init = dropout_rate

        self.time_conv_out_chans = self.chans_init * self.F1_init
        
        self.time_conv = LightweightConv1d(
            in_channels=self.chans_init, num_heads=1, depth_multiplier=self.F1_init, 
            kernel_size=self.time_kernel1_init, stride=1, padding="same", bias=True, weight_softmax=False, 
        )
        self.ssa = SSA(T_input_len_init=self.samples_init, num_channels=self.time_conv_out_chans) 

        # Layers for chanConv including dropout
        layers_chan_conv = [
            nn.Conv1d(self.time_conv_out_chans, self.F2_init, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm1d(self.F2_init), # BatchNorm layer
            nn.ELU(),
            nn.Dropout(self.dropout_rate_init) # Dropout layer
        ]
        self.chanConv = nn.Sequential(*layers_chan_conv)
        self.mixer = Mixer1D(dim=self.F2_init, kernel_sizes=self.pool_kernels_init) 

    def forward(self, x):
        if x.shape[1] != self.chans_init:
            raise ValueError(f"Input channels {x.shape[1]} != encoder's initialized channels {self.chans_init}")
        x = self.time_conv(x)  
        x, _ = self.ssa(x)     
        x_chan = self.chanConv(x) 
        feature = self.mixer(x_chan) 
        return feature

class SST_DPN(nn.Module):
    def __init__(
        self,
        chans,    
        samples,  
        num_classes=4,
        F1=DEFAULT_F1,
        F2=DEFAULT_F2,    
        time_kernel1=DEFAULT_TIME_KERNEL1, 
        pool_kernels=None,
        encoder_dropout_rate=DEFAULT_ENCODER_DROPOUT,
    ):
        super().__init__()
        self.chans_init = chans
        self.samples_init = samples
        self.num_classes_init = num_classes
        self.F1_init = F1
        self.F2_init = F2
        self.time_kernel1_init = time_kernel1
        self.pool_kernels_init = pool_kernels if pool_kernels is not None else DEFAULT_POOL_KERNELS
        self.encoder_dropout_rate_init = encoder_dropout_rate

        self.encoder = Efficient_Encoder(
            samples=self.samples_init, chans=self.chans_init,
            F1=self.F1_init, F2=self.F2_init, time_kernel1=self.time_kernel1_init,
            pool_kernels=self.pool_kernels_init, dropout_rate=self.encoder_dropout_rate_init
        )
        self.features_cache = None 

        with torch.no_grad():
            dummy_inp = torch.ones((1, self.chans_init, self.samples_init))
            out_encoder = self.encoder(dummy_inp)
            self.feat_dim_calculated = out_encoder.shape[-1] 

        self.isp = nn.Parameter(torch.randn(self.num_classes_init, self.feat_dim_calculated)) 
        self.icp = nn.Parameter(torch.randn(self.num_classes_init, self.feat_dim_calculated)) 
        
        nn.init.kaiming_normal_(self.isp, a=math.sqrt(5))
        nn.init.kaiming_normal_(self.icp, a=math.sqrt(5))

    @property 
    def feat_dim(self): return self.isp.shape[1] 

    @property 
    def num_classes(self): return self.isp.shape[0]

    def set_classifier_params(self, num_classes_new, feat_dim_new, device=None):
        print(f"SST_DPN: Re-initializing ISP and ICP. New Num Classes: {num_classes_new}, New Feat Dim: {feat_dim_new}")
        target_device = device if device is not None else self.isp.device
        self.isp = nn.Parameter(torch.randn(num_classes_new, feat_dim_new, device=target_device))
        self.icp = nn.Parameter(torch.randn(num_classes_new, feat_dim_new, device=target_device))
        nn.init.kaiming_normal_(self.isp, a=math.sqrt(5))
        nn.init.kaiming_normal_(self.icp, a=math.sqrt(5))

    def get_features(self):
        if self.features_cache is not None: return self.features_cache
        else: raise RuntimeError("No features in cache. Run forward() first.")

    def forward(self, x):
        features = self.encoder(x) 
        self.features_cache = features 
        with torch.no_grad(): 
            norm = self.isp.data.norm(p=2, dim=1, keepdim=True)
            self.isp.data = self.isp.data.div(norm + 1e-9) 
        logits = F.linear(features, self.isp)
        return logits
