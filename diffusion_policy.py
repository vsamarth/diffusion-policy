from typing import Optional
import jax
import jax.numpy as jnp
from flax import nnx
from resnet import resnet18, load_resnet18_weights
from unet import ConditionalUnet1D

class VisionEncoder(nnx.Module):
    def __init__(self, rngs: nnx.Rngs):
        # Initialize ResNet-18
        self.resnet = resnet18(rngs=rngs)
        # In Diffusion Policy, we typically remove the final FC layer
        # and use the 512-dimensional features from the global average pool.
        # Our ResNet implementation already has self.avgpool before self.fc.
        
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # x shape: (B, H, W, C) or (B, T_obs, H, W, C)
        if x.ndim == 5:
            B, T, H, W, C = x.shape
            x = x.reshape(B * T, H, W, C)
            features = self.forward_resnet(x)
            return features.reshape(B, T, -1)
        else:
            return self.forward_resnet(x)

    def forward_resnet(self, x: jnp.ndarray) -> jnp.ndarray:
        # Standard ResNet forward up to avgpool
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)

        x = self.resnet.layer1(x)
        x = self.resnet.layer2(x)
        x = self.resnet.layer3(x)
        x = self.resnet.layer4(x)

        x = self.resnet.avgpool(x)
        return x

class DiffusionPolicy(nnx.Module):
    def __init__(self, 
                 action_dim: int, 
                 obs_horizon: int, 
                 action_horizon: int,
                 state_dim: int = 0,
                 rngs: nnx.Rngs = None):
        
        self.vision_encoder = VisionEncoder(rngs=rngs)
        
        # Calculate global condition dimension
        # (obs_horizon * 512) for visual features + (obs_horizon * state_dim)
        self.vision_feature_dim = 512
        self.global_cond_dim = obs_horizon * (self.vision_feature_dim + state_dim)
        
        self.noise_predictor = ConditionalUnet1D(
            input_dim=action_dim,
            global_cond_dim=self.global_cond_dim,
            rngs=rngs
        )

    def __call__(self, 
                 noisy_actions: jnp.ndarray, 
                 timesteps: jnp.ndarray, 
                 images: jnp.ndarray, 
                 states: Optional[jnp.ndarray] = None) -> jnp.ndarray:
        """
        noisy_actions: (B, T_action, action_dim)
        timesteps: (B,)
        images: (B, T_obs, H, W, C)
        states: (B, T_obs, state_dim)
        """
        B = noisy_actions.shape[0]
        
        # 1. Encode Images
        img_features = self.vision_encoder(images) # (B, T_obs, 512)
        
        # 2. Flatten and combine conditioning
        if states is not None:
            cond = jnp.concatenate([img_features, states], axis=-1)
        else:
            cond = img_features
            
        # Flatten time dimension into feature dimension: (B, T_obs * feat_dim)
        global_cond = cond.reshape(B, -1)
        
        # 3. Predict Noise
        noise_pred = self.noise_predictor(noisy_actions, timesteps, global_cond)
        
        return noise_pred

if __name__ == "__main__":
    # Test Forward Pass
    rngs = nnx.Rngs(0)
    action_dim = 2
    obs_horizon = 2
    action_horizon = 16
    
    model = DiffusionPolicy(
        action_dim=action_dim,
        obs_horizon=obs_horizon,
        action_horizon=action_horizon,
        rngs=rngs
    )
    
    # Load pretrained ResNet weights
    load_resnet18_weights(model.vision_encoder.resnet)
    
    # Mock data
    B = 4
    noisy_actions = jnp.ones((B, action_horizon, action_dim))
    timesteps = jnp.array([1, 10, 50, 99])
    images = jnp.ones((B, obs_horizon, 224, 224, 3))
    
    print("Running forward pass...")
    noise_pred = model(noisy_actions, timesteps, images)
    print(f"Output shape: {noise_pred.shape}") # Should be (B, 16, 2)
