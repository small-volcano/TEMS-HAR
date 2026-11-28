from __future__ import annotations

import torch
from torch import nn


MSTE_VERSION = "2.2-channel-aligned-structure-fusion"


BASE_MODELS = ("cnn", "deepconvlstm", "tcn", "dscnn", "lightcnn", "shallowcnn")
PLUGIN_SUFFIXES = (
    "mste",
    "mste_c",
    "mste_t",
    "mste_s",
    "mste_ct",
    "mste_cs",
    "mste_ts",
    "se",
    "eca",
    "cbam",
    "wam",
)
AVAILABLE_MODELS = tuple(BASE_MODELS) + tuple(f"{base}_{suffix}" for base in BASE_MODELS for suffix in PLUGIN_SUFFIXES)


class MSTE(nn.Module):
    """Low-cost channel, temporal, and motion-structure enhancement for HAR."""

    def __init__(
        self,
        channels: int,
        reduction: int = 16,
        use_channel: bool = True,
        use_temporal: bool = True,
        use_structure: bool = True,
    ):
        super().__init__()
        if not (use_channel or use_temporal or use_structure):
            raise ValueError("MSTE requires at least one enabled branch.")
        self.use_channel = use_channel
        self.use_temporal = use_temporal
        self.use_structure = use_structure
        hidden = max(channels // reduction, 8)
        self.channel_gate = (
            nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Conv1d(channels, hidden, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv1d(hidden, channels, kernel_size=1),
                nn.Sigmoid(),
            )
            if use_channel
            else None
        )
        self.temporal_gate = (
            nn.Sequential(
                nn.Conv1d(channels, hidden, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv1d(hidden, 1, kernel_size=7, padding=3),
                nn.Sigmoid(),
            )
            if use_temporal
            else None
        )
        if use_structure:
            self.periodic_path = nn.Conv1d(
                channels, channels, kernel_size=5, padding=4, dilation=2, groups=channels
            )
            self.transition_path = nn.Conv1d(channels, channels, kernel_size=3, padding=1, groups=channels)
            self.impact_path = nn.Conv1d(channels, channels, kernel_size=3, padding=1, groups=channels)
            self.structure_fuse = nn.Sequential(
                nn.Conv1d(channels * 3, channels, kernel_size=1, groups=channels, bias=False),
                nn.BatchNorm1d(channels),
                nn.GELU(),
            )
        else:
            self.periodic_path = None
            self.transition_path = None
            self.impact_path = None
            self.structure_fuse = None
        self.branch_names = [
            name for name, enabled in (("channel", use_channel), ("temporal", use_temporal), ("structure", use_structure)) if enabled
        ]
        self.branch_count = int(use_channel) + int(use_temporal) + int(use_structure)
        self.branch_router = nn.Linear(self.branch_count, self.branch_count, bias=True)
        nn.init.zeros_(self.branch_router.weight)
        nn.init.zeros_(self.branch_router.bias)
        if "structure" in self.branch_names and self.branch_count > 1:
            with torch.no_grad():
                self.branch_router.bias[self.branch_names.index("structure")] = 2.0
        self.branch_router.requires_grad_(False)
        groups = 8 if channels % 8 == 0 else 1
        self.output_projection = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, groups=groups, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )
        self.residual_scale = nn.Parameter(torch.full((1, channels, 1), 0.1))

    def _branch_outputs(self, x: torch.Tensor) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
        parts: list[torch.Tensor] = []
        named: dict[str, torch.Tensor] = {}
        if self.use_channel:
            assert self.channel_gate is not None
            channel = x * self.channel_gate(x)
            parts.append(channel)
            named["channel_response"] = channel
        if self.use_temporal:
            assert self.temporal_gate is not None
            temporal = x * self.temporal_gate(x)
            parts.append(temporal)
            named["temporal_response"] = temporal
        if self.use_structure:
            assert self.periodic_path is not None
            assert self.transition_path is not None
            assert self.impact_path is not None
            assert self.structure_fuse is not None
            periodic = self.periodic_path(x)
            diff = torch.zeros_like(x)
            diff[:, :, 1:] = x[:, :, 1:] - x[:, :, :-1]
            transition = self.transition_path(diff)
            impact = self.impact_path(torch.abs(diff))
            structure = self.structure_fuse(torch.stack([periodic, transition, impact], dim=2).flatten(1, 2))
            parts.append(structure)
            named.update(
                {
                    "periodic_response": periodic,
                    "transition_response": transition,
                    "impact_response": impact,
                    "structure_response": structure,
                }
            )
        return parts, named

    def _route(self, parts: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        stacked = torch.stack(parts, dim=1)
        # The fixed-initial model shares a single set of coefficients across windows.
        weights = self.branch_router.bias.softmax(dim=0).expand(stacked.shape[0], -1)
        fused = (stacked * weights[:, :, None, None]).sum(dim=1)
        return fused, weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts, _ = self._branch_outputs(x)
        enhanced, _ = self._route(parts)
        return x + self.residual_scale * self.output_projection(enhanced)

    @torch.no_grad()
    def explain(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return branch responses for interpretability without changing forward()."""
        out: dict[str, torch.Tensor] = {}
        if self.use_channel:
            assert self.channel_gate is not None
            out["channel_gate"] = self.channel_gate(x)
        if self.use_temporal:
            assert self.temporal_gate is not None
            out["temporal_gate"] = self.temporal_gate(x)
        parts, named = self._branch_outputs(x)
        _, weights = self._route(parts)
        out.update(named)
        out["branch_weights"] = weights
        out["residual_scale"] = self.residual_scale
        return out


class SE1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)


class ECA1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=-1, keepdim=False).unsqueeze(1)
        gate = self.sigmoid(self.conv(pooled)).squeeze(1).unsqueeze(-1)
        return x * gate


class CBAM1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 4, temporal_kernel: int = 7):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.channel_mlp = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1),
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(2, 1, kernel_size=temporal_kernel, padding=temporal_kernel // 2),
            nn.Sigmoid(),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_gate = self.channel_mlp(torch.mean(x, dim=-1, keepdim=True))
        max_gate = self.channel_mlp(torch.amax(x, dim=-1, keepdim=True))
        x = x * self.sigmoid(avg_gate + max_gate)
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map = torch.amax(x, dim=1, keepdim=True)
        return x * self.temporal(torch.cat([avg_map, max_map], dim=1))


class WAM1D(nn.Module):
    """Parameter-free neuron-wise attention used by the HAR WAM baseline."""

    def __init__(self, channels: int, energy_lambda: float = 1e-4):
        super().__init__()
        self.energy_lambda = energy_lambda

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squared_deviation = (x - x.mean(dim=-1, keepdim=True)).pow(2)
        denominator = max(x.shape[-1] - 1, 1)
        variance = squared_deviation.sum(dim=-1, keepdim=True) / denominator
        inverse_energy = squared_deviation / (4.0 * (variance + self.energy_lambda)) + 0.5
        return x * torch.sigmoid(inverse_energy)


def build_plugin(name: str | None, channels: int) -> nn.Module:
    if name is None or name == "none":
        return nn.Identity()
    if name == "mste":
        return MSTE(channels)
    if name == "mste_c":
        return MSTE(channels, use_channel=True, use_temporal=False, use_structure=False)
    if name == "mste_t":
        return MSTE(channels, use_channel=False, use_temporal=True, use_structure=False)
    if name == "mste_s":
        return MSTE(channels, use_channel=False, use_temporal=False, use_structure=True)
    if name == "mste_ct":
        return MSTE(channels, use_channel=True, use_temporal=True, use_structure=False)
    if name == "mste_cs":
        return MSTE(channels, use_channel=True, use_temporal=False, use_structure=True)
    if name == "mste_ts":
        return MSTE(channels, use_channel=False, use_temporal=True, use_structure=True)
    if name == "se":
        return SE1D(channels)
    if name == "eca":
        return ECA1D(channels)
    if name == "cbam":
        return CBAM1D(channels)
    if name == "wam":
        return WAM1D(channels)
    raise ValueError(f"Unknown plugin: {name}")


class CNNHAR(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, plugin: str | None = None):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )
        self.mste = build_plugin(plugin, 128)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(128, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.features(x)
        x = self.mste(x)
        return self.head(x)


class DeepConvLSTM(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, plugin: str | None = None):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )
        self.mste = build_plugin(plugin, 128)
        self.lstm = nn.LSTM(input_size=128, hidden_size=128, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.conv(x)
        x = self.mste(x)
        x = x.transpose(1, 2)
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class TCNBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        padding = dilation * 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=padding, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=padding, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x)
        if y.shape[-1] != x.shape[-1]:
            y = y[..., : x.shape[-1]]
        return x + y


class TCNHAR(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, plugin: str | None = None):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 128, kernel_size=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            TCNBlock(128, dilation=1),
            TCNBlock(128, dilation=2),
            TCNBlock(128, dilation=4),
            TCNBlock(128, dilation=8),
        )
        self.mste = build_plugin(plugin, 128)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(128, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.stem(x)
        x = self.blocks(x)
        x = self.mste(x)
        return self.head(x)


class DSConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, in_channels, kernel_size=kernel_size, padding=padding, groups=in_channels),
            nn.BatchNorm1d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(in_channels, out_channels, kernel_size=1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DSCNNHAR(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, plugin: str | None = None):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            DSConvBlock(64, 96, kernel_size=5),
            DSConvBlock(96, 128, kernel_size=7),
            DSConvBlock(128, 128, kernel_size=9),
        )
        self.mste = build_plugin(plugin, 128)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(128, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.features(x)
        x = self.mste(x)
        return self.head(x)


class LightCNNHAR(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, plugin: str | None = None):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        self.mste = build_plugin(plugin, 64)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.features(x)
        x = self.mste(x)
        return self.head(x)


class ShallowCNNHAR(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, plugin: str | None = None):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        self.mste = build_plugin(plugin, 64)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.features(x)
        x = self.mste(x)
        return self.head(x)


def build_model(name: str, in_channels: int, num_classes: int) -> nn.Module:
    base_to_cls = {
        "cnn": CNNHAR,
        "deepconvlstm": DeepConvLSTM,
        "tcn": TCNHAR,
        "dscnn": DSCNNHAR,
        "lightcnn": LightCNNHAR,
        "shallowcnn": ShallowCNNHAR,
    }
    if name in base_to_cls:
        return base_to_cls[name](in_channels, num_classes, plugin=None)
    for suffix in PLUGIN_SUFFIXES:
        marker = f"_{suffix}"
        if name.endswith(marker):
            base = name[: -len(marker)]
            if base in base_to_cls:
                return base_to_cls[base](in_channels, num_classes, plugin=suffix)
    raise ValueError(f"Unknown model: {name}")
