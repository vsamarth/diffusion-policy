import numpy as np
from datasets import load_dataset
import jax.numpy as jnp
import jax
from tqdm import tqdm

class PushTVisionDataset:
    def __init__(self, 
                 obs_horizon=2, 
                 pred_horizon=16, 
                 image_size=(96, 96)):
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.image_size = image_size
        
        print("Loading lerobot/pusht_image from Hugging Face...")
        # We load the dataset and immediately convert to numpy for speed
        self.ds = load_dataset("lerobot/pusht_image", split="train")
        
        # 1. Pre-load and Normalize Images (0 to 1)
        # Shape: (N, H, W, C)
        print("Pre-loading images into RAM...")
        import torch
        from torchvision.transforms import functional as TF
        
        raw_images = [np.array(x) for x in tqdm(self.ds['observation.image'], desc="Images")]
        
        # Resize if necessary
        if raw_images[0].shape[:2] != self.image_size:
            print(f"Resizing images from {raw_images[0].shape[:2]} to {self.image_size}...")
            processed_images = []
            for img in tqdm(raw_images, desc="Resizing"):
                # img: (H, W, C) -> torch: (C, H, W)
                t_img = torch.from_numpy(img).permute(2, 0, 1)
                t_img = TF.resize(t_img, self.image_size, antialias=True)
                processed_images.append(t_img.permute(1, 2, 0).numpy())
            self.images = np.stack(processed_images)
        else:
            self.images = np.stack(raw_images)
            
        self.images = self.images.astype(np.float32) / 255.0
        
        # 2. Extract and Normalize States/Actions (-1 to 1)
        print("Processing states and actions...")
        self.states = np.array(self.ds['observation.state'])
        self.actions = np.array(self.ds['action'])
        self.episode_indices = np.array(self.ds['episode_index'])
        
        self.stats = self._compute_stats()
        self.norm_states = self._normalize(self.states, self.stats['state'])
        self.norm_actions = self._normalize(self.actions, self.stats['action'])
        
        # 3. Index valid windows
        # A window is valid if:
        # - It has enough past (obs_horizon)
        # - It has enough future (pred_horizon)
        # - It stays within one episode
        self.indices = []
        for i in range(len(self.ds)):
            if i < self.obs_horizon - 1 or i + self.pred_horizon > len(self.ds):
                continue
            
            # Check if episode start and end match
            if self.episode_indices[i - self.obs_horizon + 1] == self.episode_indices[i + self.pred_horizon - 1]:
                self.indices.append(i)
        
        self.indices = np.array(self.indices)
        print(f"Dataset ready. Valid sequences: {len(self.indices)}")

    def _compute_stats(self):
        return {
            'state': {'min': self.states.min(axis=0), 'max': self.states.max(axis=0)},
            'action': {'min': self.actions.min(axis=0), 'max': self.actions.max(axis=0)}
        }

    def _normalize(self, data, stats):
        return 2 * (data - stats['min']) / (stats['max'] - stats['min'] + 1e-6) - 1

    def _unnormalize(self, data, stats):
        return (data + 1) / 2 * (stats['max'] - stats['min'] + 1e-6) + stats['min']

    def get_batch(self, key, batch_size=256):
        """
        Returns a batch of:
        - images: (B, obs_horizon, H, W, C)
        - states: (B, obs_horizon, state_dim)
        - actions: (B, pred_horizon, action_dim)
        """
        # Sample random indices
        idx_choices = jax.random.choice(key, self.indices, shape=(batch_size,))
        idx_choices = np.array(idx_choices) # Convert to numpy for slicing
        
        batch_img, batch_state, batch_act = [], [], []
        
        for idx in idx_choices:
            # Past observation windows
            start_obs = idx - self.obs_horizon + 1
            end_obs = idx + 1
            
            # Future action window
            start_act = idx
            end_act = idx + self.pred_horizon
            
            batch_img.append(self.images[start_obs:end_obs])
            batch_state.append(self.norm_states[start_obs:end_obs])
            batch_act.append(self.norm_actions[start_act:end_act])
            
        return (jnp.array(batch_img), 
                jnp.array(batch_state), 
                jnp.array(batch_act))

if __name__ == "__main__":
    # Test on a small batch
    import time
    dataset = PushTVisionDataset(obs_horizon=2, pred_horizon=16)
    
    key = jax.random.PRNGKey(42)
    start = time.time()
    imgs, states, actions = dataset.get_batch(key, batch_size=256)
    end = time.time()
    
    print(f"\nBatch Shapes:")
    print(f"Images: {imgs.shape} (B, Obs, H, W, C)")
    print(f"States: {states.shape} (B, Obs, StateDim)")
    print(f"Actions: {actions.shape} (B, Pred, ActionDim)")
    print(f"\nBatch retrieval took: {end - start:.4f}s")
