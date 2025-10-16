import torch
import torch.nn as nn
from e2cnn import gspaces
from e2cnn import nn as enn

"""
Great — here’s a strictly E(2)-equivariant attention block you can use in place of MCCA.
Key idea: we build the gate from group-invariant scalars using GroupPooling over regular representations; this yields per-field scalar maps (trivial reps). We then (optionally) process those scalars with equivariant 1×1 (trivial→trivial), apply a sigmoid, repeat each scalar across its representation fiber, and multiply the original feature. Since the gate is invariant, the modulation preserves equivariance.

What you get

Drop-in: tensor in → tensor out (same C×H×W) by default.

Fully equivariant path inside (no H/W coordinate pooling).

Works even if your upstream is still plain CNN — we wrap as regular reps internally.

If you later make your whole neck ENN, set export_plain=False to keep a GeometricTensor.


Why this is equivariant

Features are modeled as regular reps; rotations/reflections act by permuting each field’s fiber.

GroupPooling produces trivial (invariant) scalars per field; processing them with trivial→trivial R2Conv keeps them invariant.

Multiplying the input by an invariant scalar preserves equivariance:
ρ(g)x⋅s=ρ(g)(x⋅s) since s is invariant.

If you want a heavier attention (two stacked trivial 1×1 layers), set gate_depth=2.
If later parts of your neck are ENN too, set export_plain=False to keep the output as a GeometricTensor.

"""


import math
import torch
import torch.nn as nn
from e2cnn import gspaces
from e2cnn import nn as enn

class ENNEquivariantAttention(nn.Module):
    """
    Strict E(2)-equivariant scalar attention:
      - Input features live in regular representations (D_N).
      - GroupPooling -> invariant scalars (trivial reps), one per regular field.
      - Optional trivial->trivial 1x1 conv stack to shape the gate.
      - Sigmoid gate is repeated over each representation fiber and multiplies the input.

    Args:
        in_channels:   C of the input tensor
        N:             order of D_N (FlipRot2dOnR2). N=8 -> 45° steps + flips
        gate_depth:    0, 1, or 2 equivariant 1x1 layers on invariants (trivial reps)
        export_plain:  True -> return torch.Tensor; False -> return GeometricTensor
        If you later make your whole neck ENN, set export_plain=False to keep a GeometricTensor.

    Notes:
        - We model the input as planes of regular reps. Each plane has size repr_size = 2*N.
        - GroupPooling returns a trivial scalar per regular plane. We then optionally mix them
          with trivial->trivial R2Convs, apply sigmoid, and expand each scalar across its fiber.
        - Because the gate is invariant (trivial), gating preserves equivariance.
    """

    def __init__(self, in_channels: int, gate_depth: int = 1, export_plain: bool = True, r2=None):
        super().__init__()
        assert gate_depth in (0, 1, 2), "gate_depth must be 0, 1, or 2"

        self.C = in_channels
        self.export_plain = export_plain

        # D_N symmetry on the plane
        self.r2 = r2 #gspaces.FlipRot2dOnR2(N=N)
        self.reg = self.r2.regular_repr
        self.triv = self.r2.trivial_repr
        self.repr_size = self.reg.size  # = 2*N

        # Number of regular fields (planes) to span ~C channels after unwrap
        self.num_planes = math.ceil(self.C / self.repr_size)

        # Types
        self.in_type   = enn.FieldType(self.r2, [self.reg]  * self.num_planes)
        self.triv_type = enn.FieldType(self.r2, [self.triv] * self.num_planes)

        # Invariant pooling over group fibers -> trivial reps
        self.gpool = enn.GroupPooling(self.in_type)  # out: triv_type

        # Optional trivial->trivial 1x1 stack to shape the gate
        def triv_conv():
            return enn.SequentialModule(
                enn.R2Conv(self.triv_type, self.triv_type, kernel_size=1, padding=0, bias=False),
                enn.InnerBatchNorm(self.triv_type),
                enn.ReLU(self.triv_type, inplace=True),
            )

        self.gate_layers = nn.ModuleList()
        for _ in range(gate_depth):
            self.gate_layers.append(triv_conv())

        # Final linear 1x1 (still trivial->trivial) before sigmoid (optional but useful)
        self.gate_out = enn.R2Conv(self.triv_type, self.triv_type, kernel_size=1, padding=0, bias=True)

    def _wrap_as_regular(self, x_t: torch.Tensor) -> enn.GeometricTensor:
        """
        Wrap a plain tensor to regular-rep FieldType.
        If C is not divisible by repr_size, pad channels with zeros to match num_planes * repr_size.
        """
        B, C, H, W = x_t.shape
        needed = self.num_planes * self.repr_size
        if C < needed:
            pad = needed - C
            x_t = torch.cat([x_t, x_t.new_zeros(B, pad, H, W)], dim=1)
        return enn.GeometricTensor(x_t, self.in_type)

    def _unwrap_trim(self, gx: enn.GeometricTensor, orig_C: int) -> torch.Tensor:
        y = gx.tensor
        return y[:, :orig_C]  # trim any channel padding

    def forward(self, x):
        # Accept both Tensor and GeometricTensor; keep original C for trimming
        if isinstance(x, enn.GeometricTensor):
            gx = x
            x_t = x.tensor
            orig_C = x_t.shape[1]
            # If gx.type != self.in_type, we could add adapters, but assume consistent usage here.
        else:
            x_t = x
            orig_C = x_t.shape[1]
            gx = self._wrap_as_regular(x_t)

        # Invariant pooling → trivial (per-regular-field scalar maps)
        s = self.gpool(gx)  # GeometricTensor with triv_type, tensor: [B, num_planes, H, W]

        # Optional trivial->trivial shaping
        for layer in self.gate_layers:
            s = layer(s)

        # Final 1x1 (trivial->trivial), then sigmoid
        s = self.gate_out(s).tensor          # [B, num_planes, H, W]
        gate_planes = torch.sigmoid(s)       # invariant scalars (per plane)

        # Expand each plane scalar over its representation fiber, then trim to C
        gate_expanded = gate_planes.repeat_interleave(self.repr_size, dim=1)  # [B, num_planes*repr_size, H, W]
        gate_expanded = gate_expanded[:, :gx.tensor.shape[1]]                 # match padded-regular channels

        # Apply gate (invariant) to regular-rep tensor (equivariance preserved)
        y_reg = gx.tensor * gate_expanded

        # Return in the same "kind" as input
        if isinstance(x, enn.GeometricTensor):
            # keep type and trim to original C if needed
            y_reg = y_reg[:, :orig_C]
            return enn.GeometricTensor(y_reg, gx.type) if not self.export_plain else y_reg
        else:
            # unwrap and trim to original C
            y_reg = y_reg[:, :orig_C]
            return y_reg


if __name__ == "__main__":
    x = torch.randn(2, 512, 16, 16)
    mcca = ENNEquivariantAttention(in_channels=512, N=8, gate_depth=1, export_plain=True)
    y = mcca(x)
    print("Input:", x.shape, "→ Output:", y.shape)  # torch.Size([2, 512, 16, 16])
