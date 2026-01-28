import torch
import torch.nn as nn
from Model.LIF import LIFLayer

class BaseModel(nn.Module):
    def __init__(self, input_size, output_size,threshold:float=10.0,target_sum_ratio:float=0.1,refactory_step_size:int=5):
        super(BaseModel, self).__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.target_sum_ratio = target_sum_ratio
        self.threshold = threshold
        self.refactory_step_size = refactory_step_size
        
        # Initialize weights
        self.W = nn.Parameter(torch.rand(input_size, output_size) * 0.1) 
        self.lif = LIFLayer(num_neurons=output_size,threshold=threshold)
        
        # Refractory period state
        self.register_buffer("refractory_count", torch.zeros(self.output_size))

    def normalize_weights(self):
        with torch.no_grad():
            # Target sum is a used as 0.1 times number of inputs
            target_sum = self.input_size * self.target_sum_ratio
            col_sums = self.W.sum(dim=0, keepdim=True)
            col_sums[col_sums == 0] = 1.0 # Avoid division by zero

            # Scale weights to scale up or down to target sum
            self.W.data.mul_(target_sum / col_sums)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T, _ = x.shape
        spikes_over_time = []
        self.reset_model()

        for t in range(T):
            x_t = x[t]
            I_t = x_t.float() @ self.W
            
            # LIF neuron update
            spikes_t = self.lif(I_t)
            
            # Mask spikes which are in refractory period
            spikes_t *= (self.refractory_count == 0).float()

            # Winner take all mechanism
            if spikes_t.any():
                # Find the winner neuron from the current spikes
                winner = torch.argmax(I_t * spikes_t)

                # Reset only the winner neuron's spike, others set to 0
                spikes_t.zero_()

                # Set only the winner neuron's spike to threshold
                spikes_t[winner] = self.threshold
                
                # Set refractory period (e.g., 5 time steps)
                self.refractory_count[winner] = self.refactory_step_size
                
                # Reset ALL other potentials slightly (Inhibition)
                self.lif.v -= self.threshold * 0.1
            
            # Decrement refractory counter
            self.refractory_count = (self.refractory_count - 1).clamp(min=0)
            
            spikes_over_time.append(spikes_t)

        return torch.stack(spikes_over_time, dim=0)
    
    def reset_model(self):
        self.lif.reset_state()
        self.refractory_count.zero_()
    