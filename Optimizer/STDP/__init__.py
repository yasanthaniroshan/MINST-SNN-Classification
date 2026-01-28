import torch
from torch.optim.optimizer import Optimizer

class STDP(Optimizer):
    """
    Custom PyTorch optimizer for STDP learning
    """
    def __init__(self, params, A_plus:float=0.01, A_minus:float=0.012, tau_pre:float=20.0, tau_post:float=20.0):
        defaults = dict(A_plus=A_plus, A_minus=A_minus, tau_pre=tau_pre, tau_post=tau_post)
        super(STDP, self).__init__(params, defaults)

        # Used decay factors instead of tracking time explicitly
        # Precompute decay factors
        self.decay_pre = torch.exp(torch.tensor(-1.0 / tau_pre))
        self.decay_post = torch.exp(torch.tensor(-1.0 / tau_post))

        # Traces will be initialized lazily per parameter
        self.state_initialized: bool = False

    def _init_state(self, W):
        # Initialize pre and post traces
        self.state['pre_trace'] = torch.zeros_like(W[:,0])      # shape (num_inputs,)
        self.state['post_trace'] = torch.zeros_like(W[0,:])     # shape (num_neurons,)

        self.state_initialized = True

    @torch.no_grad()
    def step(self, pre_spikes: torch.Tensor, post_spikes: torch.Tensor):
        """
        pre_spikes: (time_steps, num_inputs)
        post_spikes: (time_steps, num_neurons)
        """
        for group in self.param_groups:
            for p in group['params']:
                W = p
                # Initialize traces if not present
                state = self.state[p]
                if len(state) == 0:
                    state['pre_trace'] = torch.zeros(W.shape[0], device=W.device)
                    state['post_trace'] = torch.zeros(W.shape[1], device=W.device)

                pre_tr = state['pre_trace']
                post_tr = state['post_trace']

                # Process the spike train
                for t in range(pre_spikes.size(0)):
                    # Decay existing traces
                    pre_tr *= self.decay_pre
                    post_tr *= self.decay_post

                    # Get spikes at current time t
                    s_pre = pre_spikes[t]
                    s_post = post_spikes[t]

                    # Apply STDP Rule
                    # LTP: Pre-spike occurs, looks at post-trace (recent post-activity)
                    if s_post.any():
                        W += group['A_plus'] * torch.outer(pre_tr, s_post)

                    # LTD: Pre-spike triggers LTD based on POST-trace
                    if s_pre.any():
                        W -= group['A_minus'] * torch.outer(s_pre, post_tr)

                    # Update traces with new spikes
                    pre_tr += s_pre
                    post_tr += s_post

                W.clamp_(0.0, 1.0)
