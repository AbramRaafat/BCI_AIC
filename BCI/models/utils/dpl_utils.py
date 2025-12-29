import torch
import torch.nn as nn
import torch.nn.functional as F

class PrototypeLoss(nn.Module):
    def __init__(self, reduction='mean'):
        super(PrototypeLoss, self).__init__()
        self.reduction = reduction

    def forward(self, features, prototypes, targets):
        """
        Calculates the loss to make features of the same class more compact
        around their class prototype (model.icp).
        Args:
            features (torch.Tensor): Batch of features, shape (batch_size, feat_dim).
            prototypes (torch.Tensor): Class prototypes, shape (num_classes, feat_dim).
            targets (torch.Tensor): Ground truth labels for the batch, shape (batch_size,).
        Returns:
            torch.Tensor: Scalar loss value.
        """
        # Get the prototypes corresponding to the target class for each feature
        target_prototypes = prototypes[targets]  # Shape: (batch_size, feat_dim)

        # Calculate squared L2 distance between features and their target prototypes
        loss = F.mse_loss(features, target_prototypes, reduction=self.reduction)
        
        return loss

class NormIncreaseLoss(nn.Module):
    def __init__(self):
        super(NormIncreaseLoss, self).__init__()

    def forward(self, prototypes):
        """
        Calculates a loss that encourages the norm of prototypes (model.icp) to increase.
        This is achieved by minimizing the negative of the norm.
        Args:
            prototypes (torch.Tensor): Prototypes, shape (num_classes, feat_dim).
        Returns:
            torch.Tensor: Scalar loss value.
        """
        # Calculate L2 norm for each prototype vector
        norm_per_prototype = torch.norm(prototypes, p=2, dim=1) # Shape: (num_classes,)
        
        # Loss is the negative mean of these norms. Minimizing this maximizes the mean norm.
        loss = -torch.mean(norm_per_prototype)
        
        return loss
