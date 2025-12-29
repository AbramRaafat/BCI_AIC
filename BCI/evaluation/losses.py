import torch
import torch.nn as nn

class SmoothCrossEntropyLossWeighted(nn.Module):
    def __init__(self, smoothing_alpha=0.01, class_weights=None):
        super().__init__()
        self.smoothing_alpha = smoothing_alpha
        self.log_softmax = nn.LogSoftmax(dim=1)
        self.class_weights = class_weights # Tensor of weights, shape (num_classes,)

        if self.class_weights is not None:
            print(f"SmoothCrossEntropyLossWeighted initialized with class weights: {self.class_weights.tolist()}")
        else:
            print("SmoothCrossEntropyLossWeighted initialized WITHOUT class weights.")


    def forward(self, logits, targets):
        num_classes = logits.size(1)
        log_probs = self.log_softmax(logits)

        one_hot_targets = torch.zeros_like(logits).scatter_(1, targets.unsqueeze(1), 1)

        coeff_true = 1.0 - self.smoothing_alpha + (self.smoothing_alpha / num_classes)
        coeff_other = self.smoothing_alpha / num_classes
        
        # Per-sample smooth targets (before class weighting)
        # For each sample in batch, target_probs[true_class] = coeff_true
        # target_probs[other_classes] = coeff_other
        target_probs_smooth = one_hot_targets * (coeff_true - coeff_other) + coeff_other

        loss_per_sample = -torch.sum(target_probs_smooth * log_probs, dim=1)


        if self.class_weights is not None:
            if self.class_weights.device != targets.device:
                 self.class_weights = self.class_weights.to(targets.device)

            sample_weights = self.class_weights[targets] 
            loss_per_sample = loss_per_sample * sample_weights
        
        return loss_per_sample.mean()