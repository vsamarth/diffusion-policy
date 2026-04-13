from typing import Optional, Tuple
import jax
import jax.numpy as jnp
from flax import nnx

class SinusoidalPosEmb(nnx.Module):
    def __init__(self, dim: int):
        self.dim = dim

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        half_dim = self.dim // 2
        emb = jnp.log(10000) / (half_dim - 1)
        emb = jnp.exp(jnp.arange(half_dim) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = jnp.concatenate([jnp.sin(emb), jnp.cos(emb)], axis=-1)
        return emb

class Conv1dBlock(nnx.Module):
    def __init__(self, inp: int, out: int, kernel_size: int, rngs: nnx.Rngs):
        self.conv = nnx.Conv(inp, out, kernel_size=(kernel_size,), padding='SAME', rngs=rngs)
        self.gn = nnx.GroupNorm(out, min(out // 4, 32), rngs=rngs)
        self.mish = lambda x: x * jnp.tanh(jax.nn.softplus(x))

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x = self.conv(x)
        x = self.gn(x)
        x = self.mish(x)
        return x

class ConditionalResidualBlock1d(nnx.Module):
    def __init__(self, inp: int, out: int, cond_dim: int, rngs: nnx.Rngs):
        self.blocks = nnx.Sequential(
            Conv1dBlock(inp, out, 3, rngs=rngs),
            Conv1dBlock(out, out, 3, rngs=rngs)
        )
        # Time and Feature conditioning
        self.cond_mlp = nnx.Sequential(
            nnx.Linear(cond_dim, out, rngs=rngs),
            lambda x: x * jnp.tanh(jax.nn.softplus(x)), # Mish
        )
        self.residual_conv = nnx.Conv(inp, out, kernel_size=(1,), rngs=rngs) if inp != out else lambda x: x

    def __call__(self, x: jnp.ndarray, cond: jnp.ndarray) -> jnp.ndarray:
        # x: (B, T, out)
        # cond: (B, cond_dim)
        res = self.residual_conv(x)
        
        # Inject condition
        cond_feat = self.cond_mlp(cond)[:, None, :] # (B, 1, out)
        
        out = self.blocks.layers[0](x)
        out = out + cond_feat
        out = self.blocks.layers[1](out)
        
        return out + res

class ConditionalUnet1D(nnx.Module):
    def __init__(self, 
                 input_dim: int, 
                 global_cond_dim: int, 
                 diffusion_step_dim: int = 256,
                 down_dims: Tuple[int, ...] = (256, 512, 1024),
                 rngs: nnx.Rngs = None):
        
        self.time_mlp = nnx.Sequential(
            SinusoidalPosEmb(diffusion_step_dim),
            nnx.Linear(diffusion_step_dim, diffusion_step_dim * 4, rngs=rngs),
            jax.nn.mish,
            nnx.Linear(diffusion_step_dim * 4, diffusion_step_dim, rngs=rngs),
        )

        cond_dim = diffusion_step_dim + global_cond_dim
        
        # Downsampling path
        self.down_blocks = []
        curr_dim = input_dim
        for dim in down_dims:
            self.down_blocks.append(nnx.Sequential(
                ConditionalResidualBlock1d(curr_dim, dim, cond_dim, rngs=rngs),
                ConditionalResidualBlock1d(dim, dim, cond_dim, rngs=rngs),
                # Downsample via Conv1D with stride
                nnx.Conv(dim, dim, kernel_size=(3,), strides=2, padding='SAME', rngs=rngs)
            ))
            curr_dim = dim

        # Mid block
        self.mid_block1 = ConditionalResidualBlock1d(curr_dim, curr_dim, cond_dim, rngs=rngs)
        self.mid_block2 = ConditionalResidualBlock1d(curr_dim, curr_dim, cond_dim, rngs=rngs)

        # Upsampling path
        # down_dims = (256, 512, 1024)
        # hs will have shapes matching: [input_dim, 256, 512] (if we save before downsample)
        # Wait, if we save BEFORE block[2] (the downsample conv), 
        # then for first block: hs[0] has dim 256.
        # for second block: hs[1] has dim 512.
        # for third block: hs[2] has dim 1024.
        
        self.up_blocks = []
        reversed_down_dims = list(reversed(down_dims)) # [1024, 512, 256]
        
        for i in range(len(reversed_down_dims)):
            skip_dim = reversed_down_dims[i]
            # out_dim should be the next one in the reversed list, or input_dim
            if i + 1 < len(reversed_down_dims):
                out_dim = reversed_down_dims[i+1]
            else:
                out_dim = reversed_down_dims[-1] # or some base dim
                
            self.up_blocks.append(nnx.Sequential(
                nnx.ConvTranspose(curr_dim, out_dim, kernel_size=(3,), strides=2, padding='SAME', rngs=rngs),
                ConditionalResidualBlock1d(out_dim + skip_dim, out_dim, cond_dim, rngs=rngs),
                ConditionalResidualBlock1d(out_dim, out_dim, cond_dim, rngs=rngs)
            ))
            curr_dim = out_dim

        self.final_conv = nnx.Sequential(
            Conv1dBlock(curr_dim, curr_dim, 3, rngs=rngs),
            nnx.Conv(curr_dim, input_dim, kernel_size=(1,), rngs=rngs)
        )

    def __call__(self, sample: jnp.ndarray, timestep: jnp.ndarray, cond: jnp.ndarray) -> jnp.ndarray:
        # sample: (B, T, input_dim)
        # timestep: (B,)
        # cond: (B, global_cond_dim)
        
        t_emb = self.time_mlp(timestep)
        global_cond = jnp.concatenate([t_emb, cond], axis=-1)
        
        h = sample
        hs = []
        for block in self.down_blocks:
            h = block.layers[0](h, global_cond)
            h = block.layers[1](h, global_cond)
            hs.append(h) # Save before downsample
            h = block.layers[2](h)

        h = self.mid_block1(h, global_cond)
        h = self.mid_block2(h, global_cond)

        for block in self.up_blocks:
            # Upsample
            h = block.layers[0](h)
            # Concatenate residual
            h = jnp.concatenate([h, hs.pop()], axis=-1)
            h = block.layers[1](h, global_cond)
            h = block.layers[2](h, global_cond)

        return self.final_conv(h)
