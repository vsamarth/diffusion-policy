import jax
import jax.numpy as jnp
from jax import random
from flax import nnx
import optax
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_s_curve

# =============================================================================
# 1. HYPERPARAMETERS & DIFFUSION SCHEDULE
# =============================================================================
n_steps = 100
learning_rate = 5e-4
batch_size = 128
epochs = 10001

# Standard linear beta schedule
betas = jnp.linspace(1e-4, 0.02, n_steps)
alphas = 1.0 - betas
alphas_cumprod = jnp.cumprod(alphas, axis=0)
sqrt_alphas_cumprod = jnp.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = jnp.sqrt(1.0 - alphas_cumprod)

def forward_diffusion(x_0, t, key):
    noise = random.normal(key, x_0.shape)
    sqrt_a = sqrt_alphas_cumprod[t].reshape(-1, 1)
    sqrt_1_minus_a = sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1)
    x_t = sqrt_a * x_0 + sqrt_1_minus_a * noise
    return x_t, noise

# =============================================================================
# 2. FLAX NNX MODEL
# =============================================================================
class ConditionalMLP(nnx.Module):
    def __init__(self, rngs: nnx.Rngs):
        self.linear1 = nnx.Linear(3, 128, rngs=rngs)
        self.linear2 = nnx.Linear(128, 128, rngs=rngs)
        self.linear3 = nnx.Linear(128, 128, rngs=rngs)
        self.linear4 = nnx.Linear(128, 2, rngs=rngs)

    def __call__(self, x, t):
        # normalize time and concatenate: [batch, 3]
        t_norm = t.astype(jnp.float32) / n_steps
        h = jnp.concatenate([x, t_norm], axis=-1)
        
        h = nnx.relu(self.linear1(h))
        h = nnx.relu(self.linear2(h))
        h = nnx.relu(self.linear3(h))
        return self.linear4(h)

# =============================================================================
# 3. TRAINING LOGIC
# =============================================================================
def train():
    # Setup Data
    s_curve, _ = make_s_curve(10**4, noise=0.1)
    s_curve = s_curve[:, [0, 2]]
    s_curve = (s_curve - s_curve.mean(axis=0)) / s_curve.std(axis=0)
    dataset = jnp.array(s_curve)

    # Initialize Model and Optimizer in NNX
    rngs = nnx.Rngs(42)
    model = ConditionalMLP(rngs)
    # nnx.Optimizer(model, transformation)
    optimizer = nnx.Optimizer(model, optax.adam(learning_rate))

    @nnx.jit
    def train_step(model, optimizer, batch, t, step_key):
        def loss_fn(model):
            x_noisy, noise_actual = forward_diffusion(batch, t, step_key)
            noise_pred = model(x_noisy, t)
            return jnp.mean((noise_actual - noise_pred)**2)

        loss, grads = nnx.value_and_grad(loss_fn)(model)
        optimizer.update(grads)
        return loss

    print("Training Flax NNX Diffusion Model...")
    main_rng = random.PRNGKey(0)
    for epoch in range(epochs):
        main_rng, batch_key, t_key, step_key = random.split(main_rng, 4)
        
        indices = random.randint(batch_key, (batch_size,), 0, len(dataset))
        batch = dataset[indices]
        t = random.randint(t_key, (batch_size, 1), 0, n_steps)
        
        loss = train_step(model, optimizer, batch, t, step_key)
        
        if epoch % 500 == 0:
            print(f"Epoch {epoch} | Loss: {loss:.4f}")
            
    return model

# =============================================================================
# 4. SAMPLING & VISUALIZATION
# =============================================================================
def sample(model, n_samples=1000):
    rng_key = random.PRNGKey(99)
    x = random.normal(rng_key, (n_samples, 2))
    history = [np.array(x)]
    
    for i in reversed(range(n_steps)):
        rng_key, step_key = random.split(rng_key)
        t = jnp.full((n_samples, 1), i)
        
        noise_pred = model(x, t)
        
        alpha, alpha_cum, beta = alphas[i], alphas_cumprod[i], betas[i]
        z = random.normal(step_key, x.shape) if i > 0 else 0
        sigma = jnp.sqrt(beta)
        
        x = (1 / jnp.sqrt(alpha)) * (x - ((1 - alpha) / jnp.sqrt(1 - alpha_cum)) * noise_pred) + sigma * z
        
        if i % 20 == 0 or i == 0:
            history.append(np.array(x))
            
    return history

if __name__ == "__main__":
    trained_model = train()
    history = sample(trained_model)
    
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    titles = ["Initial Noise", "Step 60", "Step 20", "NNX Generated Data"]
    indices = [0, 2, 4, 5]
    
    for i, ax in enumerate(axes):
        data = history[indices[i]]
        ax.scatter(data[:, 0], data[:, 1], alpha=0.5, s=5, color='purple')
        ax.set_title(titles[i])
        ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect('equal')
        
    plt.tight_layout()
    plt.savefig("diffusion_results_nnx.png")
    print("Sampling complete. Results saved to 'diffusion_results_nnx.png'.")
