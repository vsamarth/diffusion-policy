import numpy as np
from datasets import load_dataset
import jax.numpy as jnp

class PushTDataset:
    def __init__(self, 
                 dataset_name="lerobot/pusht_image", 
                 obs_horizon=2, 
                 pred_horizon=16, 
                 batch_size=64):
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.batch_size = batch_size
        
        print(f"Loading dataset {dataset_name}...")
        self.ds = load_dataset(dataset_name, split="train")
        
        # Extract states and actions as numpy arrays for processing
        # Note: We are using the state-based observations here for a 'low-dim' demo
        # The full state in PushT (agent + block) is usually in 'observation.state'
        self.states = np.array(self.ds['observation.state']) # Shape (N, 2) or (N, 5)
        self.actions = np.array(self.ds['action'])           # Shape (N, 2)
        self.episode_indices = np.array(self.ds['episode_index'])
        
        # 1. Compute Normalization Stats (Min-Max to [-1, 1])
        self.stats = {
            'state': {
                'min': self.states.min(axis=0),
                'max': self.states.max(axis=0)
            },
            'action': {
                'min': self.actions.min(axis=0),
                'max': self.actions.max(axis=0)
            }
        }
        
        # 2. Normalize Data
        self.norm_states = self._normalize(self.states, self.stats['state'])
        self.norm_actions = self._normalize(self.actions, self.stats['action'])
        
        # 3. Create indices for valid windows
        # A window is valid if it doesn't cross episode boundaries
        self.indices = []
        for i in range(len(self.ds)):
            # Check if we have enough past for obs and enough future for pred
            if i < self.obs_horizon - 1:
                continue
            if i + self.pred_horizon > len(self.ds):
                continue
                
            # Ensure all frames in this window belong to the same episode
            ep_start = self.episode_indices[i - self.obs_horizon + 1]
            ep_end = self.episode_indices[i + self.pred_horizon - 1]
            
            if ep_start == ep_end:
                self.indices.append(i)
        
        self.indices = np.array(self.indices)
        print(f"Dataset ready. Total valid windows: {len(self.indices)}")

    def _normalize(self, data, stats):
        return 2 * (data - stats['min']) / (stats['max'] - stats['min'] + 1e-6) - 1

    def _unnormalize(self, data, stats):
        return (data + 1) / 2 * (stats['max'] - stats['min'] + 1e-6) + stats['min']

    def get_batch(self, key):
        """Yields a batch of (obs_seq, action_seq) for JAX training."""
        import jax.random as jr
        
        indices = jr.choice(key, self.indices, shape=(self.batch_size,))
        indices = np.array(indices)
        
        batch_obs = []
        batch_action = []
        
        for idx in indices:
            # Observations: [idx - obs_horizon + 1, ..., idx]
            obs = self.norm_states[idx - self.obs_horizon + 1 : idx + 1]
            # Actions: [idx, ..., idx + pred_horizon - 1]
            action = self.norm_actions[idx : idx + self.pred_horizon]
            
            batch_obs.append(obs)
            batch_action.append(action)
            
        return jnp.array(batch_obs), jnp.array(batch_action)

if __name__ == "__main__":
    # Test the dataset
    import jax
    dataset = PushTDataset(obs_horizon=2, pred_horizon=16, batch_size=4)
    key = jax.random.PRNGKey(0)
    obs, action = dataset.get_batch(key)
    
    print(f"\nBatch Observation shape: {obs.shape}")   # Expected: (batch, obs_horizon, state_dim)
    print(f"Batch Action shape: {action.shape}")        # Expected: (batch, pred_horizon, action_dim)
    print("\nFirst observation in batch (normalized):")
    print(obs[0])
