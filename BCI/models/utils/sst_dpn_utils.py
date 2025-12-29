import torch
import torch.nn as nn
import torch.nn.functional as F
import random # Added
import numpy as np # Added

# <<< --- NEW FUNCTION TO SET SEEDS --- >>>
def set_random_seeds(seed_value=42):
    """Sets random seeds for reproducibility."""
    torch.manual_seed(seed_value)
    torch.cuda.manual_seed(seed_value)
    torch.cuda.manual_seed_all(seed_value)  # if you are using multi-GPU.
    np.random.seed(seed_value)
    random.seed(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"Random seeds set to: {seed_value}")
# <<< --- END OF NEW FUNCTION --- >>>


class LightweightConv1d(nn.Module):
    def __init__(
        self,
        in_channels,
        num_heads=1,
        depth_multiplier=1, 
        kernel_size=1,
        stride=1,
        padding="same", 
        bias=True,
        weight_softmax=False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.num_heads = num_heads
        self.depth_multiplier = depth_multiplier 
        self.padding_mode_str = None 

        if isinstance(padding, str) and padding.lower() == "same":
            self.padding_mode_str = "same" 
            if self.stride == 1:
                 self.padding = (self.kernel_size - 1) // 2
            else:
                self.padding = (self.kernel_size - 1) // 2 
        elif isinstance(padding, int):
            self.padding = padding
        else:
            raise ValueError(f"Unsupported padding type: {padding}. Must be 'same' or int.")

        self.weight_softmax = weight_softmax
        self.weight = nn.Parameter(
            torch.Tensor(self.num_heads * self.depth_multiplier, 1, self.kernel_size) 
        )
        if bias:
            self.bias = nn.Parameter(torch.Tensor(self.num_heads * self.depth_multiplier)) 
        else:
            self.bias = None
        self.init_parameters()

    def init_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=torch.math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            if fan_in != 0: 
                bound = 1 / torch.math.sqrt(fan_in)
                nn.init.uniform_(self.bias, -bound, bound)
            else:
                nn.init.zeros_(self.bias)

    def forward(self, inp):
        B, C_in, T_in = inp.size() 
        H = self.num_heads 
        if C_in % H != 0:
            raise ValueError(f"in_channels ({C_in}) must be divisible by num_heads ({H})")
        c_group = C_in // H 
        
        inp_rearranged = inp.view(B, H, c_group, T_in).permute(0, 2, 1, 3).contiguous().view(B * c_group, H, T_in)
        
        weight_to_use = self.weight
        if self.weight_softmax:
            weight_to_use = F.softmax(self.weight, dim=-1)

        current_padding = self.padding 
        output_conv = F.conv1d(
            inp_rearranged, weight_to_use, self.bias,
            self.stride, current_padding, groups=self.num_heads,
        )
        hout_conv = self.weight.shape[0] 
        output = output_conv.view(B, c_group, hout_conv, -1) 
        output = output.permute(0, 2, 1, 3) 
        output = output.contiguous().view(B, hout_conv * c_group, -1) 
        return output


class VarMaxPool1D(nn.Module): 
    def __init__(self, T_unused=None, kernel_size=250, stride=None, padding=0): 
        super().__init__()
        self.kernel_size_init = kernel_size 
        if stride is None:
            self.stride_init = self.kernel_size_init 
        else:
            self.stride_init = stride
        self.padding_init = padding

    def forward(self, x):
        if x.shape[-1] == 0: 
             return torch.zeros(x.shape[0], x.shape[1], 1, device=x.device, dtype=x.dtype)
        if x.shape[-1] < self.kernel_size_init:
            current_kernel_size = x.shape[-1]
            current_stride = x.shape[-1] 
            current_padding = 0
        else:
            current_kernel_size = self.kernel_size_init
            current_stride = self.stride_init
            current_padding = self.padding_init
        if current_kernel_size <=0: 
            return torch.zeros(x.shape[0], x.shape[1], 1, device=x.device, dtype=x.dtype)

        mean_of_squares = F.avg_pool1d(x**2, current_kernel_size, current_stride, current_padding) 
        square_of_mean = (F.avg_pool1d(x, current_kernel_size, current_stride, current_padding) ** 2) 
        variance_pooled = mean_of_squares - square_of_mean 
        if variance_pooled.shape[-1] == 0: 
            return torch.zeros(x.shape[0], x.shape[1], 1, device=x.device, dtype=x.dtype)
        out = F.avg_pool1d(variance_pooled, variance_pooled.shape[-1]) 
        return out


class VarPool1D(nn.Module): 
    def __init__(self, kernel_size, stride=None, padding=None): 
        super().__init__()
        self.kernel_size_init = kernel_size
        if stride is None: self.stride_init = max(1, self.kernel_size_init // 2) 
        else: self.stride_init = stride
        if padding is None: self.padding_init = self.kernel_size_init // 4 
        else: self.padding_init = padding

    def forward(self, x):
        T_in = x.shape[-1]
        if T_in == 0: 
             return torch.zeros(x.shape[0], x.shape[1], 0, device=x.device, dtype=x.dtype)
        current_kernel_size = min(self.kernel_size_init, T_in)
        current_stride = min(self.stride_init, T_in if T_in > 0 else 1)
        current_padding = 0
        if current_kernel_size > 0 :
             current_padding = min(self.padding_init, (current_kernel_size -1) // 2)
        if current_kernel_size <= 0: 
             return torch.zeros(x.shape[0], x.shape[1], 0, device=x.device, dtype=x.dtype)

        mean_of_squares = F.avg_pool1d(x**2, current_kernel_size, current_stride, current_padding)
        square_of_mean = (F.avg_pool1d(x, current_kernel_size, current_stride, current_padding) ** 2)
        variance = mean_of_squares - square_of_mean 
        return variance


class SSA(nn.Module):
    def __init__(self, T_input_len_init, num_channels, epsilon=1e-5, mode="var", after_relu=False):
        super().__init__()
        self.num_channels = num_channels 
        self.alpha = nn.Parameter(torch.ones(1, num_channels, 1))
        self.gamma = nn.Parameter(torch.zeros(1, num_channels, 1)) 
        self.beta = nn.Parameter(torch.zeros(1, num_channels, 1))  
        self.epsilon = epsilon
        self.mode = mode
        self.after_relu = after_relu
        self.gp_kernel_size_default = 250 
        if T_input_len_init > 0 and T_input_len_init < self.gp_kernel_size_default:
            self.gp_kernel_size_default = T_input_len_init
        self.GP = VarMaxPool1D(kernel_size=self.gp_kernel_size_default)

    def forward(self, x):
        if x.shape[1] != self.num_channels:
            raise ValueError(f"SSA input num_channels {x.shape[1]} mismatch with initialized num_channels {self.num_channels}")
        if self.mode == "l2":
            embedding = (x.pow(2).sum(dim=2, keepdim=True) + self.epsilon).pow(0.5) 
            norm_denom = (embedding.pow(2).mean(dim=1, keepdim=True) + self.epsilon).pow(0.5)
            norm = self.gamma / norm_denom 
        elif self.mode == "l1":
            _x = torch.abs(x) 
            embedding = _x.sum(dim=2, keepdim=True) + self.epsilon 
            norm_denom = (torch.abs(embedding).mean(dim=1, keepdim=True) + self.epsilon) 
            norm = self.gamma / norm_denom 
        elif self.mode == "var":
            embedding_base = self.GP(x) 
            embedding = (embedding_base + self.epsilon).pow(0.5) * self.alpha 
            norm_denom = (embedding.pow(2).mean(dim=1, keepdim=True) + self.epsilon).pow(0.5) 
            norm = self.gamma / norm_denom 
        else:
            raise ValueError(f"Unknown mode for SSA: {self.mode}")
        gate = 1 + torch.tanh(embedding * norm + self.beta) 
        return x * gate, gate 


class Mixer1D(nn.Module):
    def __init__(self, dim, kernel_sizes=[50, 100, 250]):
        super().__init__()
        self.var_layers = nn.ModuleList()
        self.L_kernels = len(kernel_sizes) 
        self.dim_init = dim 
        
        if dim == 0 : 
            self.dim_per_branch = 0
        elif dim % self.L_kernels != 0:
            raise ValueError(f"Input dimension ({dim}) must be divisible by num kernel_sizes ({self.L_kernels}).")
        else:
            self.dim_per_branch = dim // self.L_kernels

        if self.dim_per_branch > 0 : 
            for k_size in kernel_sizes:
                self.var_layers.append(
                    nn.Sequential( VarPool1D(kernel_size=k_size), nn.Flatten(start_dim=1) )
                )

    def forward(self, x):
        if self.dim_per_branch == 0 or not self.var_layers: 
            return torch.empty(x.shape[0], 0, device=x.device, dtype=x.dtype) 
        if x.shape[1] != self.dim_init: 
            raise ValueError(f"Mixer1D input dim {x.shape[1]} does not match expected {self.dim_init}")

        x_split = torch.split(x, self.dim_per_branch, dim=1) 
        out_branches = []
        for i in range(self.L_kernels):
            branch_out = self.var_layers[i](x_split[i]) 
            out_branches.append(branch_out)
        y = torch.cat(out_branches, dim=1) 
        return y
