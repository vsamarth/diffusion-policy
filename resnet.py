from typing import Any, Callable, Sequence, Tuple, Union
import jax
import jax.numpy as jnp
from flax import nnx
import torch
from torchvision import models

class BasicBlock(nnx.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        stride: int = 1,
        downsample: nnx.Module = None,
        rngs: nnx.Rngs = None,
    ):
        self.conv1 = nnx.Conv(
            in_features, out_features, kernel_size=(3, 3), 
            strides=stride, padding=((1, 1), (1, 1)), use_bias=False, rngs=rngs
        )
        self.bn1 = nnx.BatchNorm(out_features, rngs=rngs)
        self.relu = nnx.relu
        self.conv2 = nnx.Conv(
            out_features, out_features, kernel_size=(3, 3), 
            strides=1, padding=((1, 1), (1, 1)), use_bias=False, rngs=rngs
        )
        self.bn2 = nnx.BatchNorm(out_features, rngs=rngs)
        self.downsample = downsample

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

class ResNet(nnx.Module):
    def __init__(
        self,
        block: type,
        layers: Sequence[int],
        num_classes: int = 1000,
        rngs: nnx.Rngs = None,
    ):
        self.in_features = 64
        self.conv1 = nnx.Conv(
            3, 64, kernel_size=(7, 7), strides=2, padding=((3, 3), (3, 3)), use_bias=False, rngs=rngs
        )
        self.bn1 = nnx.BatchNorm(64, rngs=rngs)
        self.relu = nnx.relu
        self.maxpool = lambda x: nnx.max_pool(x, window_shape=(3, 3), strides=(2, 2), padding=((1, 1), (1, 1)))

        self.layer1 = self._make_layer(block, 64, layers[0], rngs=rngs)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2, rngs=rngs)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2, rngs=rngs)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2, rngs=rngs)

        self.avgpool = lambda x: jnp.mean(x, axis=(1, 2))
        self.fc = nnx.Linear(512, num_classes, rngs=rngs)

    def _make_layer(
        self,
        block: type,
        features: int,
        blocks: int,
        stride: int = 1,
        rngs: nnx.Rngs = None,
    ) -> nnx.Sequential:
        downsample = None
        if stride != 1 or self.in_features != features:
            downsample = nnx.Sequential(
                nnx.Conv(
                    self.in_features, features, kernel_size=(1, 1), 
                    strides=stride, use_bias=False, rngs=rngs
                ),
                nnx.BatchNorm(features, rngs=rngs),
            )

        layers = []
        layers.append(block(self.in_features, features, stride, downsample, rngs=rngs))
        self.in_features = features
        for _ in range(1, blocks):
            layers.append(block(self.in_features, features, rngs=rngs))

        return nnx.Sequential(*layers)

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = self.fc(x)

        return x

def resnet18(num_classes: int = 1000, rngs: nnx.Rngs = None) -> ResNet:
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes, rngs=rngs)

def load_resnet18_weights(model: ResNet, pretrained: bool = True):
    if not pretrained:
        return

    torch_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    state_dict = torch_model.state_dict()

    def to_jax(torch_tensor):
        return jnp.array(torch_tensor.numpy())

    def copy_conv(nnx_conv, torch_name):
        weight = state_dict[f"{torch_name}.weight"]
        # Torch: [out, in, h, w] -> JAX: [h, w, in, out]
        nnx_conv.kernel.value = to_jax(weight.permute(2, 3, 1, 0))

    def copy_bn(nnx_bn, torch_name):
        nnx_bn.scale.value = to_jax(state_dict[f"{torch_name}.weight"])
        nnx_bn.bias.value = to_jax(state_dict[f"{torch_name}.bias"])
        nnx_bn.mean.value = to_jax(state_dict[f"{torch_name}.running_mean"])
        nnx_bn.var.value = to_jax(state_dict[f"{torch_name}.running_var"])

    def copy_linear(nnx_linear, torch_name):
        nnx_linear.kernel.value = to_jax(state_dict[f"{torch_name}.weight"].T)
        nnx_linear.bias.value = to_jax(state_dict[f"{torch_name}.bias"])

    def copy_block(nnx_block, torch_name):
        copy_conv(nnx_block.conv1, f"{torch_name}.conv1")
        copy_bn(nnx_block.bn1, f"{torch_name}.bn1")
        copy_conv(nnx_block.conv2, f"{torch_name}.conv2")
        copy_bn(nnx_block.bn2, f"{torch_name}.bn2")
        if nnx_block.downsample is not None:
            copy_conv(nnx_block.downsample.layers[0], f"{torch_name}.downsample.0")
            copy_bn(nnx_block.downsample.layers[1], f"{torch_name}.downsample.1")

    # Initial layer
    copy_conv(model.conv1, "conv1")
    copy_bn(model.bn1, "bn1")

    # Layers
    for i in range(1, 5):
        nnx_layer = getattr(model, f"layer{i}")
        for j in range(2):
            copy_block(nnx_layer.layers[j], f"layer{i}.{j}")

    # FC
    copy_linear(model.fc, "fc")

if __name__ == "__main__":
    rngs = nnx.Rngs(0)
    model = resnet18(rngs=rngs)
    load_resnet18_weights(model)
    
    x = jnp.ones((1, 224, 224, 3))
    y = model(x)
    print(f"Output shape: {y.shape}")
    print(f"Top 5 classes: {jnp.argsort(y[0])[-5:]}")
