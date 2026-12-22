
import torch
import torch.nn as nn


class FeatureReorientation(nn.Module):
    def __init__(self, magnitude_comp, B, y):
        """
        Implements the channel-wise feature reorientation step of the audio processing pipeline.
        """
        self.B = B
        self.y = y

        # Calculating how much zero-padding needs to be added to the bottom of the matrix to make K divisible by B.  
        # The FFT matrix has lower frequencies at row=0 (at the top of the matrix) and higher frequencies at row=n (at the bottom of the matrix). This is
        # the reverse to how it is presented in a spectrogram.
        padding = (self.B - (magnitude_comp.shape[0] % self.B)) % self.B
        self.magnitude_comp = torch.nn.functional.pad(magnitude_comp, (0, 0, 0, padding))

        self.K = self.magnitude_comp.shape[0]
        

    def forward(self):

        #print(self.magnitude_comp.shape)

        chunk_size = self.magnitude_comp.shape[1]

        #Step (i) - Splitting the features into B subbands and reversing them into the correct format shown on the diagram
        subband_features = self.magnitude_comp.reshape(self.B, self.K // self.B, chunk_size).flip([0])#

        #Step (ii) - Splitting the subbands into B/y separate feature sets of size y
        sampled_feature_sets = subband_features.reshape(self.B // self.y, self.y, self.K // self.B, chunk_size)

        # Transposing the feature sets we produced gives us the exact ordering we need for Step (ii), rearranging with sampling factor y
        sampled_feature_sets = sampled_feature_sets.permute(1, 0, 2, 3)

        #Step (iii and iv) - Reshaping to stack the subbands back along the frequency axis. We want y frequency sets of height K/B * B/y = K/y, giving us the below reshape arguments.
        #This shape stacks our separate C-SamFR features along the channel dimension, completing steps (iii) and (iv).
        proposed_CSamFR_features = sampled_feature_sets.reshape(self.y, self.K // self.y, chunk_size)
        #print(proposed_CSamFR_features.shape)
   
        return proposed_CSamFR_features