import jax
import jax.numpy as jnp
from flax import nnx
from typing import Optional
from unet import ConditionalUnet1D

class StateDiffusionPolicy(nnx.Module):
    def __init__(self, 
                 action_dim: int, 
                 obs_horizon: int, 
                 action_horizon: int,
                 state_dim: int,
                 rngs: nnx.Rngs = None):
        
        # In this version, the conditioning is simply the flattened state observations
        self.global_cond_dim = obs_horizon * state_dim
        
        self.noise_predictor = ConditionalUnet1D(
            input_dim=action_dim,
            global_cond_dim=self.global_cond_dim,
            rngs=rngs
        )

    def __call__(self, 
                 noisy_actions: jnp.ndarray, 
                 timesteps: jnp.ndarray, 
                 obs_states: jnp.ndarray) -> jnp.ndarray:
        """
        noisy_actions: (B, T_action, action_dim)
        timesteps: (B,)
        obs_states: (B, T_obs, state_dim)
        """
        B = noisy_actions.shape[0]
        
        # Flatten state observations into a single global condition vector
        global_cond = obs_states.reshape(B, -1)
        
        # Predict noise
        noise_pred = self.noise_predictor(noisy_actions, timesteps, global_cond)
        
        return noise_pred

if __name__ == "__main__":
    # Test Forward Pass
    rngs = nnx.Rngs(0)
    action_dim = 2
    state_dim = 2
    obs_horizon = 2
    action_horizon = 16
    
    model = StateDiffusionPolicy(
        action_dim=action_dim,
        obs_horizon=obs_horizon,
        action_horizon=action_horizon,
        state_dim=state_dim,
        rngs=rngs
    )
    
    # Mock data
    B = 4
    noisy_actions = jnp.ones((B, action_horizon, action_dim))
    timesteps = jnp.array([1, 10, 50, 99])
    obs_states = jnp.ones((B, obs_horizon, state_dim))
    
    print("Running forward pass (State-Only)...")
    noise_pred = model(noisy_actions, timesteps, obs_states)
    print(f"Output shape: {noise_pred.shape}") # Should be (B, 16, 2)
