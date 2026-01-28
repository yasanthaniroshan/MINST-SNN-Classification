import torch
import torch.nn as nn

class LIFLayer(nn.Module):
    def __init__(
        self,
        num_neurons,
        tau=20.0,          # Membrane time constant 
        threshold=10.0,     # Baseline threshold
        theta_plus=0.05,   # Homeostasis increment per spike
        theta_decay=0.999, # Homeostasis decay rate
        reset=0.0, # Potential reset value after spike
        dt=1.0 # Time step size
    ):
        super().__init__()

        self.num_neurons = num_neurons
        self.threshold = threshold
        self.reset = reset
        self.dt = dt
        self.theta_plus = theta_plus
        self.theta_decay = theta_decay

        # Membrane potentials
        self.register_buffer("v", torch.zeros(num_neurons))
        
        # Adaptive threshold offset
        self.register_buffer("theta", torch.zeros(num_neurons))

        # Precompute decay factor
        self.decay = torch.exp(torch.tensor(-dt / tau))

    def forward(self, input_current):
        # Leak & Integrate
        self.v = (self.v * self.decay) + input_current

        # Fire with Adaptive Threshold -> Firing condition: V >= (V_baseline + V_adaptive)
        current_threshold = self.threshold + self.theta
        spikes = (self.v >= current_threshold).float()

        # Homeostasis Update -> Winners increase threshold; everyone decays slightly back to baseline
        self.theta += self.theta_plus * spikes
        self.theta *= self.theta_decay

        # Hard Reset
        self.v = torch.where(
            spikes.bool(),
            torch.full_like(self.v, self.reset),
            self.v
        )

        return spikes

    def reset_state(self):
        """Reset potentials between samples, but keep theta learned!"""
        self.v.zero_()