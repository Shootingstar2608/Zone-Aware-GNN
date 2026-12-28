"""
models/baselines.py
===================
3 mô hình baseline để so sánh với Zone-Aware AH-GNN.
Tất cả đều dùng interface thống nhất:

    forward(X, Z=None, time_idx=None, A_static=None) → (B, N, T_out)

Models:
  1. LSTMBaseline    — temporal only, không dùng graph
  2. GCNGRUBaseline  — GCN chuẩn (shared weight) + GRU
  3. STGCNBaseline   — Spatio-Temporal GCN (Yu et al., 2018, simplified)

Chạy: python -c "from models.baselines import *; print('OK')"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ══════════════════════════════════════════════
# BASELINE 1: LSTM (Temporal-only, không graph)
# ══════════════════════════════════════════════
class LSTMBaseline(nn.Module):
    """
    Flatten tất cả node features → LSTM → FC → output.

    Mục đích: Chứng minh rằng cấu trúc đồ thị (GNN) là cần thiết.
    Nếu LSTM tốt hơn GNN thì GNN không có giá trị trên bài toán này.
    """

    def __init__(
        self,
        num_nodes: int,
        in_channels: int,
        out_channels: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.out_channels = out_channels
        self.lstm = nn.LSTM(
            input_size=num_nodes * in_channels,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, num_nodes * out_channels)

    def forward(self, X, Z=None, time_idx=None, A_static=None):
        """
        X: (B, N, T_in, F) — trục thời gian được giữ nguyên
        → out: (B, N, out_channels)
        """
        if X.ndim != 4:
            raise ValueError("LSTMBaseline expects X=(B,N,T_in,F), not flattened history")
        B, N, T, F_in = X.shape
        if F_in * N != self.lstm.input_size:
            raise ValueError("LSTM feature/node configuration does not match X")
        # Input is (B, N, T, F). LSTM expects (B, T, N*F):
        # explicitly move time before nodes; reshape alone cannot reorder axes.
        X_time_major = X.permute(0, 2, 1, 3).contiguous()
        h, _ = self.lstm(X_time_major.reshape(B, T, N * F_in))
        out = self.fc(h[:, -1, :])
        return out.view(B, N, self.out_channels)


# ══════════════════════════════════════════════
# Shared helper: Standard GCN layer (weight sharing)
# ══════════════════════════════════════════════
class _StandardGCN(nn.Module):
    """
    GCN với trọng số dùng chung cho tất cả nodes.
    Đây là chuẩn GCN (Kipf & Welling, 2017).

    H' = σ(Â · H · W)    ← W dùng chung — zone-blind
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.W = nn.Linear(in_dim, out_dim, bias=True)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, H: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """
        H: (B, N, in_dim)
        A: (N, N) hoặc (B, N, N)
        """
        if A.dim() == 2:
            # (N,N) × (B,N,in) → (B,N,in)  via einsum
            H_agg = torch.einsum("nm,bmd->bnd", A, H)
        else:
            H_agg = torch.bmm(A, H)
        return self.norm(F.relu(self.W(H_agg)))


# ══════════════════════════════════════════════
# BASELINE 2: GCN-GRU (Standard GCN + GRU)
# ══════════════════════════════════════════════
class GCNGRUBaseline(nn.Module):
    """
    GCN chuẩn (không node-specific, không adaptive adj) + GRU temporal.

    Mục đích: So sánh với Zone-Aware model — chứng minh rằng:
      (a) Adaptive adjacency là cần thiết (GCN fixed adj vs AH-GNN)
      (b) Node-specific weight là cần thiết (shared W vs ZM-Conv)
    """

    def __init__(
        self, num_nodes: int, in_channels: int, out_channels: int, hidden_dim: int = 64
    ):
        super().__init__()
        self.gcn1 = _StandardGCN(in_channels, hidden_dim)
        self.gcn2 = _StandardGCN(hidden_dim, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, out_channels)
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim

    def forward(self, X, Z=None, time_idx=None, A_static=None):
        """
        X:        (B, N, T_in, F)
        A_static: (N, N) OSRM adjacency — cố định, không adaptive
        → out:    (B, N, out_channels)
        """
        if X.ndim != 4:
            raise ValueError("GCNGRUBaseline expects X=(B,N,T_in,F), not flattened history")
        B, N, T, F_in = X.shape

        # Nếu không có A_static thì dùng identity
        if A_static is None:
            A = torch.eye(N, device=X.device)
        else:
            A = A_static

        # Apply the shared spatial encoder at every genuine timestep.
        h = X.permute(0, 2, 1, 3).reshape(B * T, N, F_in)
        h = self.gcn1(h, A)
        h = self.gcn2(h, A)  # (B, N, hidden_dim)
        h = h.reshape(B, T, N, self.hidden_dim).permute(0, 2, 1, 3)
        # GRU scans T_in steps independently for every node.
        h_r = h.reshape(B * N, T, self.hidden_dim)
        h_gru, _ = self.gru(h_r)
        h_out = h_gru[:, -1, :].reshape(B, N, self.hidden_dim)

        return self.fc(h_out)  # (B, N, out_channels)


# ══════════════════════════════════════════════
# BASELINE 3: STGCN (Spatio-Temporal GCN, simplified)
# ══════════════════════════════════════════════
class _TemporalConv(nn.Module):
    """
    Temporal convolution 1D trượt THẬT trên trục thời gian T.

    KHÔNG dùng padding (padding=0) → kernel trượt qua chuỗi thời gian và
    thu ngắn độ dài: T_out = T_in - (kernel_size - 1).
    Ví dụ kernel_size=3: 12 → 10 → 8 (đúng kiểu Gated-TCN của STGCN gốc).
    """

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(channels, channels, kernel_size, padding=0)
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, T, channels) — batch ở đây là B*N (mỗi node là 1 sequence)
        → (batch, T - kernel_size + 1, channels)
        """
        out = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.norm(F.relu(out))


class STGCNBaseline(nn.Module):
    """
    Spatio-Temporal GCN kiểu sandwich: TemporalConv → GCN → TemporalConv.
    Simplified version của Yu et al. (2018).

    Khác với bản cũ (giả T=1), bản này khôi phục ĐÚNG chiều thời gian:
        X (B, N, T_in*F) → reshape → (B, N, T_in, F)
    rồi cho TemporalConv trượt thật qua trục T_in (12 → 10 → 8),
    với GCN áp dụng độc lập tại từng bước thời gian còn lại giữa 2 lớp
    temporal conv.

    Mục đích: Benchmark với kiến trúc ST-GCN state-of-the-art.
    Không có adaptive adjacency và không có zone awareness.
    """

    def __init__(
        self,
        num_nodes: int,
        in_channels: int,
        out_channels: int,
        hidden_dim: int = 64,
        T_in: int = 12,
        F_dim: int = 4,
        kernel_size: int = 3,
    ):
        super().__init__()
        assert in_channels == T_in * F_dim, (
            f"in_channels ({in_channels}) phải bằng T_in*F_dim "
            f"({T_in}*{F_dim}={T_in * F_dim}). Hãy truyền đúng T_in/F_dim."
        )
        self.num_nodes = num_nodes
        self.T_in = T_in
        self.F_dim = F_dim
        self.hidden_dim = hidden_dim

        self.input_proj = nn.Linear(F_dim, hidden_dim)
        self.tconv1 = _TemporalConv(hidden_dim, kernel_size=kernel_size)
        self.gcn = _StandardGCN(hidden_dim, hidden_dim)
        self.tconv2 = _TemporalConv(hidden_dim, kernel_size=kernel_size)
        self.fc = nn.Linear(hidden_dim, out_channels)

    def forward(self, X, Z=None, time_idx=None, A_static=None):
        """
        X:        (B, N, T_in, F_dim)
        A_static: (N, N) OSRM adjacency — cố định
        → out:    (B, N, out_channels)
        """
        if X.ndim != 4:
            raise ValueError("STGCNBaseline expects X=(B,N,T_in,F), not flattened history")
        B, N, T, F_dim = X.shape
        if (T, F_dim) != (self.T_in, self.F_dim):
            raise ValueError(f"X time/feature shape {(T, F_dim)} != {(self.T_in, self.F_dim)}")

        if A_static is None:
            A = torch.eye(N, device=X.device)
        else:
            A = A_static

        # Project feature F_dim → hidden_dim tại mỗi bước thời gian
        h = self.input_proj(X)  # (B, N, T_in, hidden)

        # ── TemporalConv 1: trượt thật qua T_in ──
        # gộp (B, N) thành batch để Conv1d chạy độc lập trên từng node
        h = h.reshape(B * N, self.T_in, self.hidden_dim)
        h = self.tconv1(h)  # (B*N, T1, hidden), T1 = T_in-2
        T1 = h.shape[1]
        h = h.reshape(B, N, T1, self.hidden_dim)

        # ── Spatial GCN: áp dụng độc lập tại từng bước thời gian còn lại ──
        # gộp (B, T1) thành batch để GCN broadcast theo A (N,N)
        h = h.permute(0, 2, 1, 3).reshape(B * T1, N, self.hidden_dim)
        h = self.gcn(h, A)  # (B*T1, N, hidden)
        h = h.reshape(B, T1, N, self.hidden_dim).permute(
            0, 2, 1, 3
        )  # (B, N, T1, hidden)

        # ── TemporalConv 2: trượt tiếp, thu ngắn thêm ──
        h = h.reshape(B * N, T1, self.hidden_dim)
        h = self.tconv2(h)  # (B*N, T2, hidden), T2 = T1-2
        T2 = h.shape[1]
        h = h.reshape(B, N, T2, self.hidden_dim)

        # ── Pool phần thời gian còn lại (mean pooling) rồi FC ra output ──
        h_out = h.mean(dim=2)  # (B, N, hidden)
        return self.fc(h_out)  # (B, N, out_channels)


# ══════════════════════════════════════════════
# QUICK SANITY CHECK
# ══════════════════════════════════════════════
if __name__ == "__main__":
    torch.manual_seed(42)
    B, N, T_in, F_dim, T_out = 32, 17, 12, 4, 3
    F_in = T_in * F_dim  # 48 = 12 * 4, giữ nguyên interface cũ (B,N,F_in)

    X = torch.randn(B, N, F_in)
    Z = torch.randint(0, 2, (N, 8)).float()
    time_idx = torch.randint(0, 4, (B,))
    A = torch.rand(N, N)
    A = A / A.sum(dim=-1, keepdim=True)

    models = {
        "LSTMBaseline": LSTMBaseline(N, F_in, T_out),
        "GCNGRUBaseline": GCNGRUBaseline(N, F_in, T_out),
        "STGCNBaseline": STGCNBaseline(N, F_in, T_out, T_in=T_in, F_dim=F_dim),
    }

    print("=" * 50)
    print("  Baseline Model Sanity Check")
    print("=" * 50)
    for name, model in models.items():
        out = model(X, Z, time_idx, A)
        n_params = sum(p.numel() for p in model.parameters())
        assert out.shape == (B, N, T_out), f"Shape mismatch: {out.shape}"
        print(f"  ✅ {name:<20} output={tuple(out.shape)}  params={n_params:,}")
