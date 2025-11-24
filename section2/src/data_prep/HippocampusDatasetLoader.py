"""
Module loads the hippocampus dataset into RAM
"""
import os
from os import listdir
from os.path import isfile, join

import numpy as np
from medpy.io import load

from utils.utils import med_reshape

def LoadHippocampusData(root_dir, y_shape, z_shape):
    '''
    This function loads our dataset form disk into memory,
    reshaping output to common size

    Arguments:
        volume {Numpy array} -- 3D array representing the volume

    Returns:
        Array of dictionaries with data stored in seg and image fields as 
        Numpy arrays of shape [AXIAL_WIDTH, Y_SHAPE, Z_SHAPE]
    '''

    image_dir = os.path.join(root_dir, 'images')
    label_dir = os.path.join(root_dir, 'labels')

    images = [f for f in listdir(image_dir) if (
        isfile(join(image_dir, f)) and f[0] != ".")]

    out = []
    for f in images:

        # We would benefit from mmap load method here if dataset doesn't fit into memory
        # Images are loaded here using MedPy's load method. We will ignore header 
        # since we will not use it
        image, _ = load(os.path.join(image_dir, f))
        label, _ = load(os.path.join(label_dir, f))

        # TASK: normalize all images (but not labels) so that values are in [0..1] range
        image = image.astype(np.float32)
        min_val = image.min()
        max_val = image.max()
        if max_val > min_val:
            image = (image - min_val) / (max_val - min_val)
        else:
            # Degenerate case, fallback to zeros
            image = np.zeros_like(image, dtype=np.float32)


        # We need to reshape data since CNN tensors that represent minibatches
        # in our case will be stacks of slices and stacks need to be of the same size.
        # In the inference pathway we will need to crop the output to that
        # of the input image.
        # Note that since we feed individual slices to the CNN, we only need to 
        # extend 2 dimensions out of 3. We choose to extend coronal and sagittal here

        image = med_reshape(image, new_shape=(image.shape[0], y_shape, z_shape))

        # Make label match the image shape along the slice dimension
        label = med_reshape(label, new_shape=(image.shape[0], y_shape, z_shape)).astype(int)

        # Sanity check: image and label must now have the same shape
        assert image.shape == label.shape, f"Image/label shape mismatch: {image.shape} vs {label.shape}"


        # TASK: Why do we need to cast label to int?
        # ANSWER:
        # Segmentation labels represent discrete class indices (0, 1, 2, ...),
        # not continuous values. Loss functions such as CrossEntropyLoss expect
        # integer class labels (typically torch.long) rather than floats.
        # Casting to int ensures that the label maps can be used correctly
        # for indexing / loss computation and avoids numerical artefacts.


        out.append({"image": image, "seg": label, "filename": f})

    # Hippocampus dataset only takes about 300 Mb RAM, so we can afford to keep it all in RAM
    print(f"Processed {len(out)} files, total {sum([x['image'].shape[0] for x in out])} slices")
    return np.array(out)
