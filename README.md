# Orc

<img src="https://media1.tenor.com/m/6yZRyjWnwGEAAAAC/warcraft-gaming.gif" alt="Warcraft gaming GIF" width="160">

Two PyTorch optimizers for convolutional layers. **Orc** shapes momentum on the kernel's Fourier grid (like Muon-C) but splits selected complex frequency blocks into their real and imaginary parts. It applies a real polar map to each part and combines the directions in proportion to their alignment with momentum.

**UnfoldedMuon** applies Polar Express to the matrix that maps an input patch to an output. For wide matrices, it evaluates the final three stages on a smaller Gram matrix to reduce the cost.

Install with `pip install .`. Both optimizers support ordinary and transposed 1D, 2D, and 3D convolutions, including grouped layers. Use a separate optimizer for the remaining parameters.

```python
import torch
from orc import Orc, UnfoldedMuon

spatial_options = dict(lr=0.1, momentum=0.95, target=0.2, weight_decay=0.0)
spatial = Orc.from_model(model, dc_gain=1.0, **spatial_options)
# For UnfoldedMuon: spatial = UnfoldedMuon.from_model(model, **spatial_options)
weights = {id(p) for group in spatial.param_groups for p in group["params"]}
aux = torch.optim.AdamW(
    (p for p in model.parameters() if p.requires_grad and id(p) not in weights),
    lr=1e-3,
    weight_decay=0.01,
)

spatial.zero_grad(set_to_none=True)
aux.zero_grad(set_to_none=True)
loss = loss_fn(model(inputs), targets)
loss.backward()
spatial.step()
aux.step()
```

Construct the spatial optimizer before the first forward pass so it can observe convolution geometry. Call `spatial.close()` when finished. Both optimizers accept `momentum` and `target`, the physical root-mean-square (RMS) scale before the learning rate. Orc uses unit zero-frequency gain by default and accepts `dc_gain=0.5` or `2.0`. Both optimizers accept `graph_replay=True` for compatible CUDA workloads. See [AGENTS.md](AGENTS.md) for selection and tuning.
