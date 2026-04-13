import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_s_curve

# =============================================================================
# 1. HYPERPARAMETERS
# =============================================================================
n_steps = 100  # Number of diffusion steps (T). Smaller for tutorial speed.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================================
# 2. THE FORWARD PROCESS (ADDING NOISE)
# =============================================================================
# Diffusion models work by gradually adding noise to data until it becomes 
# pure Gaussian noise. We define a "variance schedule" (beta) for this.
betas = torch.linspace(1e-4, 0.02, n_steps).to(device)

# Key mathematical terms for the "reparameterization trick":
# alphas = 1 - betas
# alphas_cumprod = product of all alphas up to time t
# This allows us to jump from data x_0 to noisy x_t in one step:
# x_t = sqrt(alphas_cumprod) * x_0 + sqrt(1 - alphas_cumprod) * noise
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

def forward_diffusion(x_0, t):
    """
    Adds noise to the original data x_0 at time step t.
    Mathematical formula: q(x_t | x_0)
    """
    noise = torch.randn_like(x_0)
    
    # Extract constants for the specific time steps in the batch
    sqrt_a = sqrt_alphas_cumprod[t].view(-1, 1)
    sqrt_1_minus_a = sqrt_one_minus_alphas_cumprod[t].view(-1, 1)
    
    # x_t = mean + variance * noise
    return sqrt_a * x_0 + sqrt_1_minus_a * noise, noise

# =============================================================================
# 3. THE MODEL (THE NOISE PREDICTOR)
# =============================================================================
# The goal of training is to learn a model that can look at a noisy image (x_t)
# and the current time step (t), and predict exactly what noise was added.
class ConditionalMLP(nn.Module):
    def __init__(self):
        super().__init__()
        # We use a simple MLP because our data is just 2D points (x, y)
        self.net = nn.Sequential(
            nn.Linear(3, 128), # Input: x, y (2 dims) + time (1 dim)
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 2)   # Output: Predicted noise (2 dims)
        )

    def forward(self, x, t):
        # Normalize time to be between 0 and 1
        t_norm = t.float() / n_steps
        # Concatenate x and t: [batch, 3]
        combined = torch.cat([x, t_norm], dim=-1)
        return self.net(combined)

# =============================================================================
# 4. TRAINING
# =============================================================================
def train():
    # Generate "S-curve" data (2D points)
    s_curve, _ = make_s_curve(10**4, noise=0.1)
    s_curve = s_curve[:, [0, 2]] # Take only x and z to make it 2D
    # Standardize data to be roughly centered around 0 with unit variance
    s_curve = (s_curve - s_curve.mean(axis=0)) / s_curve.std(axis=0)
    dataset = torch.tensor(s_curve, dtype=torch.float32).to(device)

    model = ConditionalMLP().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    mse_loss = nn.MSELoss()

    print("Training Diffusion Model...")
    for epoch in range(2001):
        optimizer.zero_grad()
        
        # 1. Sample a batch of data
        indices = torch.randint(0, len(dataset), (128,))
        x_0 = dataset[indices]
        
        # 2. Sample random time steps for the batch
        t = torch.randint(0, n_steps, (128, 1)).to(device)
        
        # 3. Add noise (Forward Diffusion)
        x_noisy, noise_added = forward_diffusion(x_0, t)
        
        # 4. Predict the noise using our model
        noise_predicted = model(x_noisy, t)
        
        # 5. Calculate loss: How close was our prediction to the actual noise?
        loss = mse_loss(noise_predicted, noise_added)
        
        loss.backward()
        optimizer.step()
        
        if epoch % 500 == 0:
            print(f"Epoch {epoch} | Loss: {loss.item():.4f}")
            
    return model

# =============================================================================
# 5. SAMPLING (THE REVERSE PROCESS)
# =============================================================================
@torch.no_grad()
def sample(model, n_samples=1000):
    """
    To generate data, we start with pure Gaussian noise and 
    iteratively "subtract" the noise predicted by our model.
    """
    model.eval()
    # Start with pure noise: x_T ~ N(0, I)
    x = torch.randn(n_samples, 2).to(device)
    
    # Store steps for visualization
    history = [x.cpu().numpy()]
    
    # Iterate backwards from T-1 down to 0
    for i in reversed(range(n_steps)):
        t = torch.full((n_samples, 1), i, dtype=torch.long).to(device)
        
        # 1. Predict noise at this step
        noise_pred = model(x, t)
        
        # 2. Update x using the DDPM sampling formula:
        # x_{t-1} = 1/sqrt(alpha_t) * (x_t - (beta_t/sqrt(1-alpha_cumprod_t)) * noise_pred)
        # We also add a small amount of random noise back in (sigma) to keep the process stochastic
        alpha = alphas[i]
        alpha_cum = alphas_cumprod[i]
        beta = betas[i]
        
        if i > 0:
            noise = torch.randn_like(x)
        else:
            noise = 0 # No noise at the very last step
            
        sigma = torch.sqrt(beta) # Standard deviation of the reverse process noise
        
        x = (1 / torch.sqrt(alpha)) * (x - ((1 - alpha) / torch.sqrt(1 - alpha_cum)) * noise_pred) + sigma * noise
        
        if i % 20 == 0 or i == 0:
            history.append(x.cpu().numpy())
            
    return history

# =============================================================================
# 6. RUN AND VISUALIZE
# =============================================================================
if __name__ == "__main__":
    trained_model = train()
    sampling_history = sample(trained_model)
    
    # Plotting the results
    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    titles = ["Initial Noise", "Step 60", "Step 20", "Generated Data"]
    indices = [0, 2, 4, 5] # Pick steps from our history to show progress
    
    for i, ax in enumerate(axes):
        step_idx = indices[i]
        data = sampling_history[step_idx]
        ax.scatter(data[:, 0], data[:, 1], alpha=0.5, s=5)
        ax.set_title(titles[i])
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_aspect('equal')
        
    plt.tight_layout()
    plt.savefig("diffusion_results.png")
    print("Sampling complete. Results saved to 'diffusion_results.png'.")
    plt.show()
