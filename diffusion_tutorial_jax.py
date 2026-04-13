import jax
import jax.numpy as jnp
from jax import random, grad, jit, vmap
import flax.linen as nn
from flax.training import train_state
import optax
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_s_curve

# =============================================================================
# 1. HYPERPARAMETERS & SETUP
# =============================================================================
n_steps = 100
learning_rate = 1e-3
batch_size = 128
epochs = 2001

# Diffusion Schedule (Standard linear beta schedule)
betas = jnp.linspace(1e-4, 0.02, n_steps)
alphas = 1.0 - betas
alphas_cumprod = jnp.cumprod(alphas, axis=0)
sqrt_alphas_cumprod = jnp.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = jnp.sqrt(1.0 - alphas_cumprod)

# =============================================================================
# 2. FORWARD DIFFUSION (JAX-style: pure function)
# =============================================================================
def forward_diffusion(x_0, t, key):
    """
    Adds noise to x_0 at time step t using JAX random keys.
    Note: In JAX, we explicitly pass the 'key' for randomness.
    """
    noise = random.normal(key, x_0.shape)
    
    # x_t = sqrt(alpha_bar) * x_0 + sqrt(1 - alpha_bar) * noise
    sqrt_a = sqrt_alphas_cumprod[t].reshape(-1, 1)
    sqrt_1_minus_a = sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1)
    
    x_t = sqrt_a * x_0 + sqrt_1_minus_a * noise
    return x_t, noise

# =============================================================================
# 3. THE FLAX MODEL (NOISE PREDICTOR)
# =============================================================================
class ConditionalMLP(nn.Module):
    @nn.compact
    def __call__(self, x, t):
        # normalize time
        t_norm = t.astype(jnp.float32) / n_steps
        # concatenate input [x, y, t]
        combined = jnp.concatenate([x, t_norm], axis=-1)
        
        # simple MLP
        h = nn.Dense(128)(combined)
        h = nn.relu(h)
        h = nn.Dense(128)(h)
        h = nn.relu(h)
        h = nn.Dense(128)(h)
        h = nn.relu(h)
        return nn.Dense(2)(h) # predict 2D noise

# =============================================================================
# 4. TRAINING STATE & LOSS
# =============================================================================
# In Flax, we bundle the model parameters and the optimizer into a 'TrainState'
def create_train_state(rng, learning_rate):
    model = ConditionalMLP()
    params = model.init(rng, jnp.ones((1, 2)), jnp.ones((1, 1)))['params']
    tx = optax.adam(learning_rate)
    return train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx)

@jit
def train_step(state, batch, t, rng):
    """
    A single training step, JIT-compiled for speed.
    """
    # 1. Split random key for noise addition
    noise_key, _ = random.split(rng)
    
    # 2. Forward diffusion (get noisy x_t and the noise we want to predict)
    x_noisy, noise_actual = forward_diffusion(batch, t, noise_key)
    
    # 3. Define the loss function inside grad()
    def loss_fn(params):
        noise_pred = state.apply_fn({'params': params}, x_noisy, t)
        return jnp.mean((noise_actual - noise_pred)**2)
    
    # 4. Compute gradients and update state
    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    state = state.apply_gradients(grads=grads)
    return state, loss

# =============================================================================
# 5. TRAINING LOOP
# =============================================================================
def train():
    # Setup data
    s_curve, _ = make_s_curve(10**4, noise=0.1)
    s_curve = s_curve[:, [0, 2]]
    s_curve = (s_curve - s_curve.mean(axis=0)) / s_curve.std(axis=0)
    dataset = jnp.array(s_curve)

    # Initialize JAX keys and state
    rng = random.PRNGKey(42)
    rng, init_rng = random.split(rng)
    state = create_train_state(init_rng, learning_rate)

    print("Training JAX Diffusion Model...")
    for epoch in range(epochs):
        # Split key for this iteration
        rng, batch_rng, t_rng, step_rng = random.split(rng, 4)
        
        # Sample batch and time steps
        indices = random.randint(batch_rng, (batch_size,), 0, len(dataset))
        batch = dataset[indices]
        t = random.randint(t_rng, (batch_size, 1), 0, n_steps)
        
        # Step
        state, loss = train_step(state, batch, t, step_rng)
        
        if epoch % 500 == 0:
            print(f"Epoch {epoch} | Loss: {loss:.4f}")
            
    return state

# =============================================================================
# 6. SAMPLING (REVERSE DIFFUSION)
# =============================================================================
def sample(state, n_samples=1000, rng_key=random.PRNGKey(0)):
    """
    Iteratively denoise starting from pure noise.
    """
    # Start from pure noise x_T
    x = random.normal(rng_key, (n_samples, 2))
    history = [np.array(x)]
    
    for i in reversed(range(n_steps)):
        # Split key for this denoising step
        rng_key, step_key = random.split(rng_key)
        t = jnp.full((n_samples, 1), i)
        
        # 1. Predict noise
        noise_pred = state.apply_fn({'params': state.params}, x, t)
        
        # 2. DDPM update step
        alpha = alphas[i]
        alpha_cum = alphas_cumprod[i]
        beta = betas[i]
        
        # Only add noise if we're not at the last step (i > 0)
        z = random.normal(step_key, x.shape) if i > 0 else 0
        sigma = jnp.sqrt(beta)
        
        # x_{t-1} calculation
        x = (1 / jnp.sqrt(alpha)) * (x - ((1 - alpha) / jnp.sqrt(1 - alpha_cum)) * noise_pred) + sigma * z
        
        if i % 20 == 0 or i == 0:
            history.append(np.array(x))
            
    return history

# =============================================================================
# 7. RUN AND VISUALIZE
# =============================================================================
if __name__ == "__main__":
    final_state = train()
    sampling_history = sample(final_state)
    
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    titles = ["Initial Noise", "Step 60", "Step 20", "JAX Generated Data"]
    indices = [0, 2, 4, 5]
    
    for i, ax in enumerate(axes):
        data = sampling_history[indices[i]]
        ax.scatter(data[:, 0], data[:, 1], alpha=0.5, s=5, color='orange')
        ax.set_title(titles[i])
        ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect('equal')
        
    plt.tight_layout()
    plt.savefig("diffusion_results_jax.png")
    print("Sampling complete. Results saved to 'diffusion_results_jax.png'.")
    plt.show()
