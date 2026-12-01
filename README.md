# GAConv

Official GAConv module for **Gaussian-guided adaptive convolution for infrared small target detection** (accepted in *Science of Remote Sensing*, 2026, article 100549).

> **Scope:** This repository provides the GAConv module, a usage example, and module-level tests.

## Introduction

Small infrared targets often occupy only a few pixels amid structured clutter. GA-Conv introduces an input-conditioned Gaussian-like spatial prior into convolution kernel responses. Its prior is soft: the learned mixing factor can retain more of the original kernel response when the input calls for it. The module is intended for infrared target detection and can be inserted into a convolutional feature extractor.

## Method overview

1. **Dynamic Gaussian Prior Learning (DGPL)** encodes each input feature map into latent mean and log variance, samples a latent variable during training, and decodes an input-specific mixing factor. Evaluation uses the mean latent by default. The returned KL divergence remains connected to autograd.
2. **Gaussian-guided spatial modulation** blends each learned kernel with a fixed Gaussian spatial template using that sample's mixing factor. The implementation applies the resulting kernel independently to each sample, including when batch size exceeds one.
3. **Selective Convolution Feature Fusion (SCFF)** uses channel-wise softmax weights to combine responses from multiple kernel sizes. With a single kernel size, the selection weight is necessarily one; this configuration has no effective branch selection.

![GAConv architecture showing DGPL, Gaussian-guided convolution, and selective convolution feature fusion](assets/fig3.jpg)

## Installation

Python 3.12, PyTorch 2.13.0 (CPU build) and NumPy 2.3.5 are the versions used for the local module checks. The following command installs the tested package versions. For CUDA, select a compatible PyTorch build using the [official selector](https://pytorch.org/get-started/locally/).

```bash
python -m pip install -r requirements.txt
```

The published experiment records used a separate CUDA environment; this requirements file covers the standalone module, not the missing host training stack.

## Usage

```python
import torch
from models import DGPLCorrected, GAConv

features = torch.randn(2, 16, 32, 32)
module = GAConv(16, 32, k=(3, 5))
output, kl = module(features, return_kl=True)
loss = output.square().mean() + 0.01 * kl
loss.backward()

print(output.shape)  # torch.Size([2, 32, 32, 32])
```

For a minimal model integration, place `GAConv` in a PyTorch `nn.Module` like any other convolutional block and add its returned KL term to the training objective. The test suite contains a small synthetic integration example.

```bash
python -m unittest discover -s tests -v
```

## Experiments

The paper reports experiments on IRSTD-1K, NUDT-SIRST, SIRST-V2, and NUAA-SIRST. For experiment configurations, training protocols, evaluation settings, and results, please refer to the paper.

## Citation

Tao Wei, Jiachen Peng, Peidong Qiao, Yangfan Zhang, Xuehao Gao, Xin Zhang, and Shijie Zhao. "Gaussian-guided adaptive convolution for infrared small target detection." *Science of Remote Sensing*, 2026, article 100549. DOI pending verification.

## License

MIT. See [LICENSE](LICENSE).
