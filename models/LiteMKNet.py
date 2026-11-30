import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_
from mamba_ssm import Mamba

class KANLinear(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        grid_size=5,
        spline_order=3
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        step = 2.0 / grid_size
        grid = (
            torch.arange(
                -spline_order,
                grid_size + spline_order + 1,
                dtype=torch.float32
            ) * step - 1.0
        )
        self.register_buffer("grid", grid)

        self.base_weight = nn.Parameter(
            torch.empty(out_features, in_features)
        )

        self.spline_weight = nn.Parameter(
            torch.empty(
                out_features,
                in_features,
                grid_size + spline_order
            )
        )

        self.spline_scaler = nn.Parameter(
            torch.ones(out_features, in_features)
        )

        nn.init.kaiming_uniform_(
            self.base_weight, a=math.sqrt(5)
        )
        nn.init.normal_(
            self.spline_weight,
            mean=0.0,
            std=0.1 / grid_size
        )

    def b_splines(self, x):
        if x.ndim != 2 or x.shape[1] != self.in_features:
            raise ValueError(
                f" [B, {self.in_features}]，"
                f" {tuple(x.shape)}"
            )
        basis_dtype = (
            torch.float32
            if x.dtype in (torch.float16, torch.bfloat16)
            else x.dtype
        )

        values = x.to(basis_dtype).unsqueeze(-1)
        grid = self.grid.to(dtype=basis_dtype)

        bases = (
            (values >= grid[:-1])
            & (values < grid[1:])
        ).to(basis_dtype)

        for order in range(1, self.spline_order + 1):
            left = (
                (values - grid[:-(order + 1)])
                / (
                    grid[order:-1]
                    - grid[:-(order + 1)]
                )
            )
            right = (
                (grid[order + 1:] - values)
                / (
                    grid[order + 1:]
                    - grid[1:-order]
                )
            )

            bases = (
                left * bases[..., :-1]
                + right * bases[..., 1:]
            )

        return bases.contiguous()

    def forward(self, x):
        base_output = F.linear(
            F.silu(x),
            self.base_weight
        )

        spline_weight = (
            self.spline_weight
            * self.spline_scaler.unsqueeze(-1)
        )

        bases = self.b_splines(x)

        spline_output = F.linear(
            bases.flatten(1).to(spline_weight.dtype),
            spline_weight.flatten(1)
        )

        return base_output + spline_output


class SAB(nn.Module):
    def __init__(self):
        super().__init__()

        self.shared_conv2d = nn.Conv2d(
            in_channels=2,
            out_channels=1,
            kernel_size=7,
            stride=1,
            padding=9,
            dilation=3,
            bias=True
        )

    def forward(self, *features):
        spatial_weights = []

        for x in features:
            avg_map = x.mean(
                dim=1, keepdim=True
            )
            max_map = x.amax(
                dim=1, keepdim=True
            )

            descriptor = torch.cat(
                [avg_map, max_map],
                dim=1
            )

            weight = torch.sigmoid(
                self.shared_conv2d(descriptor)
            )
            spatial_weights.append(weight)

        return tuple(spatial_weights)
    
class KSE(nn.Module):
    def __init__(
        self,
        channels=(32, 48, 64, 96),
        reduction=16
    ):
        super().__init__()

        self.channels = tuple(channels)
        total_channels = sum(self.channels)
        hidden_channels = max(
            1, total_channels // reduction
        )

        self.avgpool = nn.AdaptiveAvgPool2d(1)

        self.channel_conv = nn.Conv1d(
            1, 1,
            kernel_size=3,
            padding=1,
            bias=False
        )
        self.kan_down = KANLinear(
            total_channels,
            hidden_channels
        )
        self.relu = nn.ReLU()
        self.stage_heads = nn.ModuleList([
            KANLinear(hidden_channels, c)
            for c in self.channels
        ])

    def forward(self, *features):
        descriptor = torch.cat([
            self.avgpool(x).flatten(1)
            for x in features
        ], dim=1)

        descriptor = self.channel_conv(
            descriptor.unsqueeze(1)
        ).squeeze(1)
        hidden = self.relu(
            self.kan_down(descriptor)
        )
        return tuple(
            torch.sigmoid(head(hidden)).reshape(
                hidden.shape[0], c, 1, 1
            )
            for head, c in zip(
                self.stage_heads,
                self.channels
            )
        )

class AEKAN(nn.Module):
    def __init__(
        self,
        channels=(32, 48, 64, 96),
        reduction=16
    ):
        super().__init__()

        self.sab = SAB()
        self.kse = KSE(
            channels=channels,
            reduction=reduction
        )

    def forward(self, t2,t3, t4, t5):
        features = (t2,t3, t4, t5)
        spatial_weights = self.sab(*features)
        spatial_features = tuple(
            x * weight
            for x, weight in zip(
                features, spatial_weights
            )
        )
        refined_features = tuple(
            x + spatial
            for x, spatial in zip(
                features, spatial_features
            )
        )
        channel_weights = self.kse(
            *refined_features
        )
        outputs = tuple(
            refined * channel + spatial
            for refined, channel, spatial in zip(
                refined_features,
                channel_weights,
                spatial_features
            )
        )

        return outputs

class BRM(nn.Module):
    def __init__(
        self,
        hidden_dim=4,
        lam=0.5,
        temperature=1.0,
        eps=1e-6
    ):
        super().__init__()

        self.num_branches = 4
        self.lam = lam
        self.temperature = temperature
        self.eps = eps

        self.scorer = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )

        self.last_probs = None
        self.last_gates = None

    def forward(self, z1, z2, z3, z4):

        branches = [z1, z2, z3, z4]

        abs_mean_list = []
        energy_list = []

        for z in branches:

            # [B, Cb, H, W] -> [B]
            abs_mean = z.abs().mean(dim=(1, 2, 3))

            # [B, Cb, H, W] -> [B]
            energy = torch.sqrt(
                z.pow(2).mean(dim=(1, 2, 3))
                + self.eps
            )

            abs_mean_list.append(abs_mean)
            energy_list.append(energy)

        A = torch.stack(abs_mean_list, dim=1)
        E = torch.stack(energy_list, dim=1)

        A_norm = A / torch.sqrt(
            A.pow(2).mean(dim=1, keepdim=True)
            + self.eps
        )

        E_norm = E / torch.sqrt(
            E.pow(2).mean(dim=1, keepdim=True)
            + self.eps
        )

        descriptor = torch.stack(
            [A_norm, E_norm],
            dim=-1
        )

        scores = self.scorer(descriptor).squeeze(-1)

        probs = F.softmax(
            scores / self.temperature,
            dim=1
        )

        gates = 1.0 + self.lam * (
            4.0 * probs - 1.0
        )
        
        self.last_probs = probs.detach()
        self.last_gates = gates.detach()

        outputs = []

        for i, z in enumerate(branches):
            g = gates[:, i].view(
                -1, 1, 1, 1
            )

            outputs.append(z * g)

        return (
            outputs[0],
            outputs[1],
            outputs[2],
            outputs[3]
        )

class PLGM(nn.Module):
    def __init__(
        self,
        in_dim,
        out_dim,
        d_state=16,
        d_conv=4,
        expand=2
    ):
        super().__init__()
        if out_dim <= 0 or out_dim % 4 != 0:
            raise ValueError(
                "out_dim must be positive and divisible by 4."
            )

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.dim = out_dim
        self.branch_dim = out_dim // 4
        if in_dim != out_dim:
            self.input_proj = nn.Conv2d(
                in_dim,
                out_dim,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True
            )
        else:
            self.input_proj = nn.Identity()
        self.dwconvs = nn.ModuleList([
            nn.Conv2d(
                self.branch_dim,
                self.branch_dim,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=self.branch_dim,
                bias=True
            )
            for _ in range(4)
        ])
        self.mamba = Mamba(
            d_model=self.branch_dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand
        )
        self.mamba_norm = nn.LayerNorm(self.branch_dim)
        self.brm = BRM(
            hidden_dim=4,
            lam=0.5,
            temperature=1.0
            )
        self.out_norm = nn.LayerNorm(out_dim)
        self.out_proj = nn.Conv2d(
            out_dim,
            out_dim,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True
            )

    @staticmethod
    def _horizontal_serpentine_scan(x):
        B, C, H, W = x.shape

        x = x.permute(0, 2, 3, 1).contiguous()

        row_index = torch.arange(
            H, device=x.device
        ).view(1, H, 1, 1)

        odd_row = row_index % 2 == 1

        x_reverse = torch.flip(x, dims=[2])
        x = torch.where(odd_row, x_reverse, x)

        return x.reshape(B, H * W, C)

    @staticmethod
    def _horizontal_serpentine_inverse(seq, H, W):
        B, L, C = seq.shape

        if L != H * W:
            raise ValueError(
                f"Sequence length {L} != H * W ({H * W})."
            )

        x = seq.reshape(B, H, W, C)

        row_index = torch.arange(
            H, device=x.device
        ).view(1, H, 1, 1)

        odd_row = row_index % 2 == 1

        x_reverse = torch.flip(x, dims=[2])
        x = torch.where(odd_row, x_reverse, x)

        return x.permute(0, 3, 1, 2).contiguous()

    @classmethod
    def _vertical_serpentine_scan(cls, x):
        x = x.transpose(2, 3).contiguous()
        return cls._horizontal_serpentine_scan(x)

    @classmethod
    def _vertical_serpentine_inverse(cls, seq, H, W):
        x = cls._horizontal_serpentine_inverse(
            seq,
            H=W,
            W=H
        )

        return x.transpose(2, 3).contiguous()

    def _bidirectional_mamba(self, seq):
        forward_out = self.mamba(seq)
        reverse_seq = torch.flip(seq, dims=[1])
        backward_out = self.mamba(reverse_seq)
        backward_out = torch.flip(backward_out, dims=[1])
        return 0.5 * (forward_out + backward_out)

    def _mamba_feature(self, x, vertical=False):
        H, W = x.shape[-2:]

        if vertical:
            seq = self._vertical_serpentine_scan(x)
        else:
            seq = self._horizontal_serpentine_scan(x)

        seq = self.mamba_norm(seq)
        seq = self._bidirectional_mamba(seq)

        if vertical:
            return self._vertical_serpentine_inverse(seq, H, W)

        return self._horizontal_serpentine_inverse(seq, H, W)

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(
                "Expected input shape [B, C, H, W]."
            )

        if x.shape[1] != self.in_dim:
            raise ValueError(
                f"Expected {self.in_dim} input channels, "
                f"got {x.shape[1]}."
            )
        x = self.input_proj(x)
        x1, x2, x3, x4 = torch.chunk(
            x,
            chunks=4,
            dim=1
        )
        m1 = self._mamba_feature(x1, vertical=False)
        m2 = self._mamba_feature(x2, vertical=False)
        m3 = self._mamba_feature(x3, vertical=True)
        m4 = self._mamba_feature(x4, vertical=True)
        z1 = x1 + self.dwconvs[0](x1) + m1
        z2 = x2 + self.dwconvs[1](x2) + m2
        z3 = x3 + self.dwconvs[2](x3) + m3
        z4 = x4 + self.dwconvs[3](x4) + m4
        z1, z2, z3, z4 = self.brm(
            z1,
            z2,
            z3,
            z4
            )
        
        out= torch.cat(
            [z1, z2, z3, z4],
            dim=1
        )
        out = out.permute(0, 2, 3, 1).contiguous()
        out = self.out_norm(out)
        out = out.permute(0, 3, 1, 2).contiguous()
        out = self.out_proj(out)
        return out
    
class LiteMkNet(nn.Module):
    def __init__(
        self,
        num_classes=1,
        input_channels=3,
        c_list=[16, 32, 48, 64, 96, 128]
    ):
        super(LiteMKNet, self).__init__()

        self.encoder1 = nn.Conv2d(
            input_channels,
            c_list[0],
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.encoder2 = nn.Conv2d(
            c_list[0],
            c_list[1],
            kernel_size=3,
            stride=1,
            padding=1
        )
        
        self.encoder3 = nn.Conv2d(
            c_list[1],
            c_list[2],
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.encoder4 = PLGM(
            in_dim=c_list[2],
            out_dim=c_list[3]
            )
        self.encoder5 = PLGM(
            in_dim=c_list[3],
            out_dim=c_list[4]
            )
        self.encoder6 = PLGM(
            in_dim=c_list[4],
            out_dim=c_list[5]
            )
        self.decoder1 = PLGM(
            in_dim=c_list[5],
            out_dim=c_list[4]
            )
        self.decoder2 = PLGM(
            in_dim=c_list[4],
            out_dim=c_list[3]
            )
        
        self.decoder3 = PLGM(
            in_dim=c_list[3],
            out_dim=c_list[2] 
            )

        self.decoder4 = nn.Conv2d(
            c_list[2],
            c_list[1],
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.decoder5 = nn.Conv2d(
            c_list[1],
            c_list[0],
            kernel_size=3,
            stride=1,
            padding=1
        )

        self.ebn1 = nn.GroupNorm(4, c_list[0])
        self.ebn2 = nn.GroupNorm(4, c_list[1])
        self.ebn3 = nn.GroupNorm(4, c_list[2])
        self.ebn4 = nn.GroupNorm(4, c_list[3])
        self.ebn5 = nn.GroupNorm(4, c_list[4])

        self.dbn1 = nn.GroupNorm(4, c_list[4])
        self.dbn2 = nn.GroupNorm(4, c_list[3])
        self.dbn3 = nn.GroupNorm(4, c_list[2])
        self.dbn4 = nn.GroupNorm(4, c_list[1])
        self.dbn5 = nn.GroupNorm(4, c_list[0])
        
        # Segmentation head
        self.final = nn.Conv2d(
            c_list[0],
            num_classes,
            kernel_size=1
        )
        
        self.fuse2 = nn.Conv2d(
            2 * c_list[1], c_list[1],
            kernel_size=1,
            bias=True
            )
        self.fuse3 = nn.Conv2d(
            2 * c_list[2], c_list[2],
            kernel_size=1,
            bias=True
            )
        self.fuse4 = nn.Conv2d(
            2 * c_list[3], c_list[3],
            kernel_size=1,
            bias=True
            )
        self.fuse5 = nn.Conv2d(
            2 * c_list[4], c_list[4],
            kernel_size=1,
            bias=True
            )
        
        for name, module in self.named_modules():
            if ".mamba" in name:
                continue
            self._init_weights(module)
        for module in self.modules():
            if isinstance(module, BRM):
                nn.init.zeros_(
                    module.scorer[-1].weight
                    )
                nn.init.zeros_(
                    module.scorer[-1].bias
                    )
        self.ae_kan = AEKAN(
            channels=(
                c_list[1],
                c_list[2],
                c_list[3],
                c_list[4]
                ),
            reduction=16
            )

    def _init_weights(self, m):

        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)

            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

        elif isinstance(m, (nn.Conv1d, nn.Conv2d)):
            nn.init.kaiming_normal_(
                m.weight,
                mode='fan_out',
                nonlinearity='relu'
            )

            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        out = self.ebn1(self.encoder1(x))
        out = F.gelu(F.max_pool2d(out, 2, 2))
        t1 = out

        out = self.ebn2(self.encoder2(out))
        out = F.gelu(F.max_pool2d(out, 2, 2))
        t2 = out

        out = self.ebn3(self.encoder3(out))
        out = F.gelu(F.max_pool2d(out, 2, 2))
        t3 = out

        out = self.encoder4(out)
        out = self.ebn4(out)
        out = F.gelu(
            F.max_pool2d(out, 2, 2)
            )
        t4 = out

        out = self.encoder5(out)
        out = self.ebn5(out)
        out = F.gelu(
            F.max_pool2d(out, 2, 2)
            )
        t5 = out
        skip2, skip3, skip4, skip5 = self.ae_kan(
            t2,t3, t4, t5
            )
        

        out = self.encoder6(out)
        out = F.gelu(out)

        out5 = self.decoder1(out)
        out5 = self.dbn1(out5)
        out5 = F.gelu(out5)
        out5 = self.fuse5(
            torch.cat([out5, skip5], dim=1)
            )
        
        out4 = self.decoder2(out5)
        out4 = self.dbn2(out4)
        out4 = F.gelu(out4)
        out4 = F.interpolate(
            out4,
            scale_factor=2,
            mode='bilinear',
            align_corners=True
            )
        out4 = self.fuse4(
            torch.cat([out4, skip4], dim=1)
            )
        
        out3 = self.decoder3(out4)
        out3 = F.gelu(self.dbn3(out3))
        out3 = F.interpolate(
            out3,
            scale_factor=2,
            mode='bilinear',
            align_corners=True
        )
        out3 = self.fuse3(
            torch.cat([out3, skip3], dim=1)
            )

        out2 = self.dbn4(self.decoder4(out3))
        out2 = F.gelu(out2)
        out2 = F.interpolate(
            out2,
            scale_factor=2,
            mode='bilinear',
            align_corners=True
        )
        out2 = self.fuse2(
            torch.cat([out2, skip2], dim=1)
            )
        
        out1 = self.dbn5(self.decoder5(out2))
        out1 = F.gelu(out1)
        out1 = F.interpolate(
            out1,
            scale_factor=2,
            mode='bilinear',
            align_corners=True
        )
        out1 = out1 + t1
        
        out0 = F.interpolate(
            self.final(out1),
            scale_factor=2,
            mode='bilinear',
            align_corners=True
        )

        return torch.sigmoid(out0)