"""
Contains class that runs inferencing
"""
import torch
import numpy as np

from networks.RecursiveUNet import UNet

from utils.utils import med_reshape

class UNetInferenceAgent:
    """
    Stores model and parameters and some methods to handle inferencing
    """
    def __init__(self, parameter_file_path='', model=None, device="cpu", patch_size=64):

        self.model = model
        self.patch_size = patch_size
        self.device = device

        if model is None:
            self.model = UNet(num_classes=3)

        if parameter_file_path:
            self.model.load_state_dict(torch.load(parameter_file_path, map_location=self.device))

        self.model.to(device)

    def single_volume_inference_unpadded(self, volume):
        """
        Runs inference on a single volume of arbitrary patch size,
        padding it to the conformant size first

        Arguments:
            volume {Numpy array} -- 3D array representing the volume

        Returns:
            3D NumPy array with prediction mask
        """
        # Volume shape: [X, Y, Z]; we need [X, patch_size, patch_size]
        original_shape = volume.shape
        padded_volume = med_reshape(volume, new_shape=(original_shape[0], self.patch_size, self.patch_size))

        # Run inference on padded volume
        padded_pred = self.single_volume_inference(padded_volume)

        # Crop back to original [X, Y, Z]
        x = original_shape[0]
        y = original_shape[1]
        z = original_shape[2]

        return padded_pred[:x, :y, :z]


    def single_volume_inference(self, volume):
        """
        Runs inference on a single volume of conformant patch size

        Arguments:
            volume {Numpy array} -- 3D array representing the volume

        Returns:
            3D NumPy array with prediction mask
        """
        self.model.eval()

        # Assuming volume is a numpy array of shape [X,Y,Z] and we need to slice X axis
        slices = []

        # TASK: Write code that will create mask for each slice across the X (0th) dimension. After 
        # that, put all slices into a 3D Numpy array.
        with torch.no_grad():
            for i in range(volume.shape[0]):
                slc = volume[i, :, :]  # [Y, Z]
                # Normalize type and shape: [1,1,H,W]
                tensor = torch.from_numpy(slc.astype("float32"))[None, None, ...].to(self.device)
                logits = self.model(tensor)                     # [1, C, H, W]
                pred_slice = torch.argmax(logits, dim=1)        # [1, H, W]
                pred_slice_np = pred_slice.cpu().numpy()[0]     # [H, W]
                slices.append(pred_slice_np)

        mask = np.stack(slices, axis=0).astype(np.uint8)        # [X, Y, Z]

        return mask

