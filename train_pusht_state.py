import jax
import jax.numpy as jnp
from flax import nnx
import optax
import numpy as np
from tqdm import tqdm
from state_diffusion_policy import StateDiffusionPolicy
from pusht_dataset import PushTDataset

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
        sqrt_a = self.sqrt_alphas_cumprod[t][:, None, None]
        sqrt_1_minus_a = self.sqrt_one_minus_alphas_cumprod[t][:, None, None]
        return sqrt_a * x_0 + sqrt_1_minus_a * noise

# =============================================================================
# 2. TRAINING LOGIC
# =============================================================================
def train():
    # --- Hyperparameters ---
    batch_size = 256 # Higher for low-dim
    n_epochs = 10001
    learning_rate = 1e-4
    obs_horizon = 2
    pred_horizon = 16
    action_dim = 2
    n_diffusion_steps = 100

    # --- Setup Data ---
    dataset = PushTDataset(obs_horizon=obs_horizon, pred_horizon=pred_horizon, batch_size=batch_size)
    state_dim = dataset.states.shape[-1]
    
    # --- Setup Model ---
    rngs = nnx.Rngs(42)
    model = StateDiffusionPolicy(
        action_dim=action_dim,
        obs_horizon=obs_horizon,
        action_horizon=pred_horizon,
        state_dim=state_dim,
        rngs=rngs
    )
    
    # --- Scheduler & Optimizer ---
    scheduler = DDPMScheduler(n_steps=n_diffusion_steps)
    optimizer = nnx.Optimizer(model, optax.adamw(learning_rate, weight_decay=1e-6))

    @nnx.jit
    def train_step(model, optimizer, states, actions, t, noise):
        def loss_fn(model):
            noisy_actions = scheduler.add_noise(actions, t, noise)
            noise_pred = model(noisy_actions, t, states)
            return jnp.mean((noise - noise_pred)**2)

        loss, grads = nnx.value_and_grad(loss_fn)(model)
        optimizer.update(grads)
        return loss

    # --- Training Loop ---
    print(f"\nStarting State-Only Training (Epochs: {n_epochs})...")
    main_key = jax.random.PRNGKey(0)
    
    for epoch in range(n_epochs):
        main_key, subkey = jax.random.split(main_key)
        
        # 1. Get Batch
        # States: (B, T_obs, D_state), Actions: (B, T_pred, D_act)
        states, actions = dataset.get_batch(subkey)
        
        # 2. Sample random time steps and noise
        main_key, t_key, noise_key = jax.random.split(main_key, 3)
        t = jax.random.randint(t_key, (batch_size,), 0, n_diffusion_steps)
        noise = jax.random.normal(noise_key, actions.shape)
        
        # 3. Step
        loss = train_step(model, optimizer, states, actions, t, noise)
        
        if epoch % 500 == 0:
            print(f"Epoch {epoch:5d} | Loss: {loss:.6f}")

    return model, scheduler

if __name__ == "__main__":
    trained_model, scheduler = train()
    print("\nTraining complete.")
