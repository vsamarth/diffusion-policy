import jax
import jax.numpy as jnp
from flax import nnx
import optax
import numpy as np
from tqdm import tqdm
from diffusion_policy import DiffusionPolicy, load_resnet18_weights
from pusht_vision_dataset import PushTVisionDataset

# =============================================================================
# 1. DIFFUSION SCHEDULER (DDPM)
# =============================================================================
class DDPMScheduler:
    def __init__(self, n_steps=100, beta_start=1e-4, beta_end=0.02):
        self.n_steps = n_steps
        self.betas = jnp.linspace(beta_start, beta_end, n_steps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = jnp.cumprod(self.alphas, axis=0)
        self.sqrt_alphas_cumprod = jnp.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = jnp.sqrt(1.0 - self.alphas_cumprod)

    def add_noise(self, x_0, t, noise):
        # x_0: (B, T, D), t: (B,), noise: (B, T, D)
        sqrt_a = self.sqrt_alphas_cumprod[t][:, None, None]
        sqrt_1_minus_a = self.sqrt_one_minus_alphas_cumprod[t][:, None, None]
        return sqrt_a * x_0 + sqrt_1_minus_a * noise

# =============================================================================
# 2. TRAINING LOGIC
# =============================================================================
def train():
    # --- Hyperparameters ---
    batch_size = 64
    n_epochs = 5000
    learning_rate = 1e-4
    obs_horizon = 2
    pred_horizon = 16
    action_dim = 2
    n_diffusion_steps = 100

    # --- Setup Data ---
    dataset = PushTVisionDataset(obs_horizon=obs_horizon, pred_horizon=pred_horizon, image_size=(224, 224))
    
    # --- Setup Model ---
    rngs = nnx.Rngs(42)
    model = DiffusionPolicy(
        action_dim=action_dim,
        obs_horizon=obs_horizon,
        action_horizon=pred_horizon,
        rngs=rngs
    )
    # Load ImageNet weights for the ResNet part
    load_resnet18_weights(model.vision_encoder.resnet)
    
    # --- Scheduler & Optimizer ---
    scheduler = DDPMScheduler(n_steps=n_diffusion_steps)
    optimizer = nnx.Optimizer(model, optax.adamw(learning_rate, weight_decay=1e-6))

    @nnx.jit
    def train_step(model, optimizer, images, actions, t, noise):
        def loss_fn(model):
            # images: (B, T_obs, H, W, C)
            # actions: (B, T_pred, D)
            # t: (B,)
            # noise: (B, T_pred, D)
            
            # Add noise to the action sequence
            noisy_actions = scheduler.add_noise(actions, t, noise)
            
            # Predict noise
            noise_pred = model(noisy_actions, t, images)
            
            # MSE Loss
            return jnp.mean((noise - noise_pred)**2)

        loss, grads = nnx.value_and_grad(loss_fn)(model)
        optimizer.update(grads)
        return loss

    # --- Training Loop ---
    print(f"\nStarting Training (Epochs: {n_epochs})...")
    main_key = jax.random.PRNGKey(0)
    
    for epoch in range(n_epochs):
        main_key, subkey = jax.random.split(main_key)
        
        # 1. Get Batch
        # Images: (B, T_obs, 96, 96, 3), Actions: (B, T_pred, 2)
        images, _, actions = dataset.get_batch(subkey, batch_size=batch_size)
        
        # 2. Sample random time steps and noise
        main_key, t_key, noise_key = jax.random.split(main_key, 3)
        t = jax.random.randint(t_key, (batch_size,), 0, n_diffusion_steps)
        noise = jax.random.normal(noise_key, actions.shape)
        
        # 3. Step
        loss = train_step(model, optimizer, images, actions, t, noise)
        
        if epoch % 100 == 0:
            print(f"Epoch {epoch:5d} | Loss: {loss:.6f}")

    return model, scheduler

# =============================================================================
# 3. SAMPLING (INFERENCE)
# =============================================================================
@jax.jit
def sample_actions(model, scheduler, images, rng_key):
    """
    Generate actions from images using iterative denoising.
    images: (1, T_obs, H, W, C)
    """
    B = images.shape[0]
    T_pred = 16
    D = 2
    
    # Start with pure noise
    rng_key, noise_key = jax.random.split(rng_key)
    x = jax.random.normal(noise_key, (B, T_pred, D))
    
    def scan_fn(x, t_idx):
        t = jnp.full((B,), t_idx)
        
        # 1. Predict noise
        noise_pred = model(x, t, images)
        
        # 2. DDPM Step
        alpha = scheduler.alphas[t_idx]
        alpha_cum = scheduler.alphas_cumprod[t_idx]
        beta = scheduler.betas[t_idx]
        
        # We need a new random key for each step's noise (z)
        # However, for simplicity in JAX scan, we'll handle noise slightly differently 
        # or use a deterministic sigma for this tutorial.
        sigma = jnp.sqrt(beta)
        
        # x_{t-1} calculation
        x_prev = (1 / jnp.sqrt(alpha)) * (
            x - ((1 - alpha) / jnp.sqrt(1 - alpha_cum)) * noise_pred
        )
        
        # Add noise back if not at t=0
        # (For a fully functional sample, you'd pass keys into scan, but let's keep it simple)
        return x_prev, None

    # Reverse through time: T-1 down to 0
    # Note: A real DDPM sampler uses random noise at each step. 
    # This is a simplified deterministic version (like DDIM with eta=0).
    indices = jnp.arange(scheduler.n_steps - 1, -1, -1)
    final_actions, _ = jax.lax.scan(scan_fn, x, indices)
    
    return final_actions

if __name__ == "__main__":
    trained_model, scheduler = train()
    print("\nTraining complete.")
    
    # Save model state (Optional)
    # state = nnx.state(trained_model)
    # ...
