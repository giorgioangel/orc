# Optimizer guide

## Choose an optimizer

- Start with `UnfoldedMuon` for classification or when step time is the priority. It was faster on the tested wide dense layers and the larger 3D segmentation workload.
- Try `Orc` when frequency-wise updates may help, especially for flow matching. It was faster than `UnfoldedMuon` on the tested compact 2D flow-matching workload.
- Put **1×1 convolution kernels on AdamW**. Use AdamW also for biases, normalization parameters, and linear layers. Orc uses a joint Fourier map for depthwise layers and other groups with fewer than 64 channels on either side.

## Tune the learning rate

- Keep the auxiliary AdamW settings fixed. Tune each spatial optimizer separately.
- Start with `0.05, 0.1, 0.2` at the default RMS target of `0.2` and momentum of `0.95`. If an edge wins, try one rate beyond it.
- A higher learning rate than AdamW can give a similar update size because both spatial optimizers normalize their directions. Compare actual update sizes before transferring rates. Tune weight decay separately if needed.

## Tune Orc's DC gain

- Start with `dc_gain=1.0`. After tuning the learning rate, try `0.5` for less movement in the constant spatial component or `2.0` for more.
- Past results suggest trying 0.5× for compact 2D flow matching and 2× for image classification. Confirm on your workload.
- Settle on a gain using paired validation runs. Compare quality at equal updates and equal time. Keep `1.0` if neither variant wins clearly.

## Use CUDA Graph replay

- Keep eager as the default. Try full-step replay for repeated, fixed-shape CUDA steps with reusable buffers.
- Capture forward, backward, and both optimizer steps together. Disable optimizer-only replay inside that capture. Use a capture-compatible learning-rate schedule or keep eager.
- Verify update parity and measure capture cost as well as warmed step time. Replay helped the compact 2D workload much more than the larger 3D workload. A likely reason is that launch overhead can dominate steps with many short kernels, while large 3D convolutions spend more of the step computing.
