import torch

class PoissonEncoder(object):
    def __init__(self, time_steps):
        self.time_steps = time_steps

    def __call__(self, image):
        # Flatten the image: (1, 28, 28) -> (784,)
        flattened = image.view(-1)
        
        # Repeat the image across the time dimension: (time_steps, 784)
        # We treat pixel intensity as a probability [0, 1]
        repeated = flattened.repeat(self.time_steps, 1)
        
        # Generate spikes: 1 if random_val < probability, else 0
        spike_train = torch.bernoulli(repeated)
        
        return spike_train