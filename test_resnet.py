import jax
import jax.numpy as jnp
from flax import nnx
import torch
from torchvision import models
import numpy as np
from resnet import resnet18, load_resnet18_weights

def test_resnet18_comparison():
    # 1. Setup JAX model
    rngs = nnx.Rngs(0)
    jax_model = resnet18(rngs=rngs)
    load_resnet18_weights(jax_model)
    # Set to eval mode for BatchNorm
    jax_model.eval()

    # 2. Setup Torch model
    torch_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    torch_model.eval()

    # 3. Create random input
    # Torch: [N, C, H, W]
    # JAX: [N, H, W, C]
    np_input = np.random.randn(1, 3, 224, 224).astype(np.float32)
    torch_input = torch.from_numpy(np_input)
    jax_input = jnp.array(np_input.transpose(0, 2, 3, 1))

    # 4. Forward pass
    with torch.no_grad():
        torch_output = torch_model(torch_input).numpy()
    
    jax_output = jax_model(jax_input)
    jax_output = np.array(jax_output)

    # 5. Compare
    print(f"Torch output shape: {torch_output.shape}")
    print(f"JAX output shape: {jax_output.shape}")
    
    diff = np.abs(torch_output - jax_output)
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)
    
    print(f"Max difference: {max_diff}")
    print(f"Mean difference: {mean_diff}")
    
    # Check top-k predictions
    torch_top5 = np.argsort(torch_output[0])[-5:]
    jax_top5 = np.argsort(jax_output[0])[-5:]
    
    print(f"Torch top 5: {torch_top5}")
    print(f"JAX top 5: {jax_top5}")
    
    assert np.allclose(torch_output, jax_output, atol=1e-4), f"Outputs not close enough! Max diff: {max_diff}"
    assert np.array_equal(torch_top5, jax_top5), "Top 5 predictions do not match!"
    
    print("Test passed!")

if __name__ == "__main__":
    test_resnet18_comparison()
