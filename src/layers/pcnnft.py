import torch
import torch.nn as nn
import torch.nn.functional as F


"""

When people mention a Parallel Convolutional Neural Network with Fourier (sometimes written as Fourie or Fourier), 
they usually mean an architecture that combines convolutions in the spatial domain with Fourier transforms in the 
frequency domain, arranged in parallel branches

1. Motivation

Standard CNNs use convolution filters that capture local spatial patterns (edges, textures, shapes).

But many signals (especially images, hyperspectral data, medical scans, UAV imagery, etc.) also have meaningful 
frequency-domain features (e.g., periodic patterns, global structures).

Fourier transforms (FFT or DFT) give a global, frequency-based representation.

A Parallel CNN Fourier model processes the input simultaneously in spatial and frequency domains, and 
then fuses the features.



2. Architecture

Typical design:

Branch 1 (CNN branch): Input → convolutional layers → feature maps (spatial patterns).

Branch 2 (Fourier branch): Input → FFT (2D or 1D depending on data) → magnitude/phase separation → convolutional or 
fully connected layers for frequency features.

Fusion layer: Concatenate or add features from both branches.

Classifier/Regressor: Dense layers for output (class_m probabilities, regression values, etc.).

This structure is why it’s called a Parallel CNN — two or more branches run in parallel, each focusing on a different 
representation of the data.


3. Variants

PCNN-Fourier (Parallel CNN with Fourier transform): used in medical imaging, hyperspectral image classification, 
speech processing, etc.

Hybrid CNN-Fourier networks: some layers replace convolution with Fourier convolution (multiplying in frequency 
space is equivalent to convolution in spatial space).

Fourier Neural Operator (FNO): a related but more advanced model using Fourier transforms to learn mappings of 
functions (e.g., PDE solvers).

4. Advantages

Captures both local detail (via convolutions) and global structure (via Fourier domain).

Often improves generalization, especially in datasets with textures, periodicity, or noise.

Can reduce parameters (FFT operations can be cheaper than large receptive field convolutions).\


A Parallel Convolutional Neural Network with Fourier is a hybrid architecture that processes data in parallel 
branches — one in the spatial domain with CNNs, and one in the frequency domain with Fourier transforms — and fuses 
them for richer feature extraction.


1. Local + Global Features Together

Standard CNN: learns local features (edges, textures, small objects). To get global context, you need many layers or large kernels/dilated convolutions.

PCNN-Fourier: adds a Fourier branch that directly captures global, frequency-based structure (periodicity, orientation, large-scale patterns).
👉 You get both local detail (spatial branch) and global context (frequency branch) in one block.

🔹 2. Efficiency in Capturing Long-Range Dependencies

Convolutions expand their receptive field slowly (layer by layer).

Fourier transform sees the entire image at once, since frequency domain inherently encodes long-range interactions.
👉 PCNN-Fourier can learn long-distance dependencies more efficiently than deep CNN stacks.

🔹 3. Robustness to Noise & Variability

Noise often shows up as high-frequency components.

Fourier branch can learn to emphasize low/mid-frequency patterns and suppress noisy frequencies.
👉 Better robustness in noisy real-world datasets (like UAV aerial images, medical scans, hyperspectral data).

🔹 4. Compact Representation

Frequency features can compress global structure into fewer coefficients.

Sometimes fewer parameters are needed than a very deep CNN trying to learn the same global info.
👉 More parameter-efficient for certain tasks.

🔹 5. Complementary Information

CNN branch learns where things are (spatial localization).

Fourier branch learns how things repeat/oscillate (frequency signature).

Fusion → richer, complementary feature set → better accuracy.

🔹 6. Faster Training / Better Convergence

Because global frequency information is available early, optimization has an easier time finding relevant features.
👉 Often leads to faster convergence and avoids CNNs overfitting to local noise.

🔹 7. Better Generalization Across Domains

Frequency characteristics often transfer better between datasets than pixel-level textures.
👉 PCNN-Fourier can generalize better in domain-shift scenarios (e.g., UAV → satellite images, or different cameras in medical imaging).


A standard CNN is excellent at local spatial features, but struggles with global dependencies and frequency structure.
PCNN-Fourier overcomes this by running a parallel Fourier branch, which makes it:

more robust,

more efficient at capturing global patterns,

and often better at generalizing to unseen data.


Multiple scales (FPN/PAFPN)

You can insert this block at each scale (e.g., 80×80, 40×40, 20×20) in your feature pyramid.

That way, every resolution gets spatial+frequency fusion.

Small kernels

If H or W is very small (like 7×7 or 5×5), FFT won’t add much value because frequency bins are too few.

Best payoff is for medium–large kernels (≥16×16).

Computation overhead

FFT is O(N log N) and can be heavier than a few 3×3 convs if the feature map is small.

For UAV/real-time necks, you may want to use it only on one or two key scales.



A) Fourier branch

fft2 + fftshift per channel → complex spectrum.

Build robust features: log1p(|X|), cos(phase), sin(phase) and process them with small convs.

Optional learned radial low-pass mask focuses on informative low frequencies; parameters are learned end-to-end.

Stays in frequency-feature space (no IFFT needed). If you prefer a strict “frequency convolution ≈ spatial convolution”,
you can swap the conv stack with learned complex filtering + IFFT.

B) Spatial branch

Standard Conv-BN-SiLU stack for local details.

Fusion

Concatenate, then 1×1 + 3×3 to mix and refine.


Regression (yaw/pitch/roll): set num_classes=3 or output 6 for (cos,sin) pairs and normalize.

IFFT variant: Multiply spectrum by learned complex weights, then ifft2 back and continue with spatial convs.

Multi-scale: Run the block at multiple resolutions and sum/concat.

Stability: safe_log1p + cos/sin(phase) avoids phase wrapping and extreme magnitudes.


"""



# ---------- Small helpers ----------

class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=None, groups=1, act=True):
        super().__init__()
        if p is None:  # "same" padding
            p = (k - 1) // 2
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


def to_polar(x_fft):
    """x_fft: complex tensor (B, C, H, W) -> magnitude (real), phase (real)"""
    mag = torch.abs(x_fft)
    phase = torch.angle(x_fft)
    return mag, phase


def phase_to_sin_cos(phase):
    """Avoids discontinuity at π wraparound."""
    return torch.cos(phase), torch.sin(phase)


def safe_log1p(x, eps=1e-6):
    return torch.log1p(torch.clamp(x, min=eps))


# ---------- Fourier branch ----------

class FourierBranch(nn.Module):
    """
    Frequency-domain processing:
      1) FFT2 per channel
      2) Build features from magnitude (log1p) + phase (cos,sin)
      3) Optional low-frequency cropping via soft radial mask
      4) Lightweight convs in frequency feature space
      5) Map back to spatial size with a learned projection (no IFFT required)
    """
    def __init__(self, in_ch, mid_ch=64, out_ch=128, use_mask=True):
        super().__init__()
        self.use_mask = use_mask

        # Project (mag, cos, sin) from C -> 3C, then reduce with 1x1
        self.reduce = ConvBNAct(in_ch * 3, mid_ch, k=1, act=True)
        self.proc = nn.Sequential(
            ConvBNAct(mid_ch, mid_ch, k=3),
            ConvBNAct(mid_ch, mid_ch, k=3),
        )
        self.expand = ConvBNAct(mid_ch, out_ch, k=1)

        if use_mask:
            # Soft radial mask parameters (learned scalar radius & steepness)
            self.log_radius = nn.Parameter(torch.tensor(0.0))   # initial radius ~ 1.0 after exp
            self.log_k = nn.Parameter(torch.tensor(1.5))        # steepness

    @staticmethod
    def _radial_grid(h, w, device):
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, steps=h, device=device),
            torch.linspace(-1, 1, steps=w, device=device),
            indexing="ij",
        )
        r = (xx**2 + yy**2).sqrt()  # [H, W], 0 at center, 1 at corners
        return r

    def forward(self, x):
        """
        x: (B, C, H, W) real
        returns: (B, out_ch, H, W)
        """
        B, C, H, W = x.shape

        # FFT in frequency domain
        # Use fftshift to center low-frequencies for better masking intuition
        Xf = torch.fft.fftshift(torch.fft.fft2(x, norm="ortho"), dim=(-2, -1))  # complex

        mag, phase = to_polar(Xf)
        mag = safe_log1p(mag)  # stabilize scale
        c, s = phase_to_sin_cos(phase)

        freq_feat = torch.cat([mag, c, s], dim=1)  # (B, 3C, H, W)

        if self.use_mask:
            # Build a soft radial low-pass mask in [0,1]
            r = self._radial_grid(H, W, x.device)       # (H, W)
            radius = torch.exp(self.log_radius)         # > 0
            k = torch.exp(self.log_k)                   # > 0
            mask = torch.sigmoid((radius - r) * k)      # center ~1, edges ~0
            freq_feat = freq_feat * mask.unsqueeze(0).unsqueeze(0)

        y = self.reduce(freq_feat)
        y = self.proc(y)
        y = self.expand(y)
        return y


# ---------- Spatial (CNN) branch ----------

class SpatialBranch(nn.Module):
    def __init__(self, in_ch, out_ch=128, depth=2):
        super().__init__()
        layers = [ConvBNAct(in_ch, out_ch, k=3)]
        for _ in range(depth - 1):
            layers += [ConvBNAct(out_ch, out_ch, k=3)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ---------- Parallel fusion block ----------

class ParallelFourierCNNBlock(nn.Module):
    """
    Parallel block: Spatial CNN || Fourier branch -> concat -> 1x1 fuse
    """
    def __init__(self, in_ch, out_ch, spatial_ch=128, fourier_mid=64, fourier_ch=128, use_mask=True):
        super().__init__()
        self.spatial = SpatialBranch(in_ch, out_ch=spatial_ch, depth=2)
        self.fourier = FourierBranch(in_ch, mid_ch=fourier_mid, out_ch=fourier_ch, use_mask=use_mask)
        self.fuse = nn.Sequential(
            ConvBNAct(spatial_ch + fourier_ch, out_ch, k=1),
            ConvBNAct(out_ch, out_ch, k=3),
        )

    def forward(self, x):
        s = self.spatial(x)   # (B, spatial_ch, H, W)
        f = self.fourier(x)   # (B, fourier_ch, H, W)
        y = torch.cat([s, f], dim=1)
        return self.fuse(y)


# ---------- Example: tiny model using the block ----------

class ParallelFourierCNN(nn.Module):
    """
    Example backbone head using two stacked parallel blocks.
    Change `num_classes` to regression dims for regression tasks.
    """
    def __init__(self, in_ch=3, num_classes=10):
        super().__init__()
        self.stem = nn.Sequential(
            ConvBNAct(in_ch, 32, k=3),
            ConvBNAct(32, 64, k=3),
        )
        self.block1 = ParallelFourierCNNBlock(64, out_ch=128, spatial_ch=96, fourier_mid=48, fourier_ch=96)
        self.block2 = ParallelFourierCNNBlock(128, out_ch=192, spatial_ch=128, fourier_mid=64, fourier_ch=128)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(192, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        return self.head(x)


# ---------- Quick sanity check ----------
if __name__ == "__main__":
    model = ParallelFourierCNN(in_ch=3, num_classes=5)
    inp = torch.randn(2, 3, 128, 128)
    out = model(inp)
    print(out.shape)  # -> (2, 5)
