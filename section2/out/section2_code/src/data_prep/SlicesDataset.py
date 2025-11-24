"""
Module for Pytorch dataset representations
"""

import torch
from torch.utils.data import Dataset

class SlicesDataset(Dataset):
    """
    This class represents an indexable Torch dataset
    which could be consumed by the PyTorch DataLoader class
    """
    def __init__(self, data):
        self.data = data

        # Build a flat list of (volume_index, slice_index) pairs
        # so that __getitem__ always knows which volume & slice to use.
        self.slices = []
        for vol_idx, case in enumerate(self.data):
            n_slices = case["image"].shape[0]  # assume axis 0 is the slice dimension
            for slice_idx in range(n_slices):
                self.slices.append((vol_idx, slice_idx))

    def __getitem__(self, idx):
        """
        This method is called by PyTorch DataLoader class to return a sample with id idx

        Arguments: 
            idx {int} -- id of sample

        Returns:
            Dictionary of 2 Torch Tensors of dimensions [1, H, W]
        """
        slc = self.slices[idx]   # (volume_index, slice_index)
        vol_idx, slice_idx = slc

        sample = dict()
        sample["id"] = idx

        # Get numpy slices [H, W]
        img_slice = self.data[vol_idx]["image"][slice_idx, :, :]
        seg_slice = self.data[vol_idx]["seg"][slice_idx, :, :]

        # Add channel dimension -> [1, H, W] and convert to Torch tensors
        sample["image"] = torch.from_numpy(img_slice[None, ...].astype("float32"))
        sample["seg"] = torch.from_numpy(seg_slice[None, ...].astype("int64"))

        return sample

    def __len__(self):
        """
        This method is called by PyTorch DataLoader class to return number of samples in the dataset

        Returns:
            int
        """
        return len(self.slices)
