from functools import lru_cache   # lru_cache用于缓存函数结果
import torch
from torch import nn


def apply_rotary_emb(   # 用于对输入张量应用旋转位置编码
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    y1 = x1 * cos - x2 * sin   # 对应旋转矩阵的第一行
    y2 = x2 * cos + x1 * sin   # 对应旋转矩阵的第二行
    return torch.cat((y1, y2), dim=-1).to(x.dtype)   # [x1, x2] → [x1*cos - x2*sin, x2*cos + x1*sin]


class RotaryEmbedding(nn.Module):

    def __init__(
        self,
        head_size: int,    # head_size: 注意力头的大小
        rotary_dim: int,   # 旋转编码的维度
        max_position_embeddings: int,   # 最大位置嵌入数量
        base: float,   # 旋转编码的基础频率参数
    ) -> None:
        super().__init__()

        self.head_size = head_size
        assert rotary_dim == head_size

        inv_freq = 1.0 / (base**(torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))

        t = torch.arange(max_position_embeddings, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    @torch.compile
    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_sin = self.cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        query = apply_rotary_emb(query, cos, sin)
        key = apply_rotary_emb(key, cos, sin)
        return query, key


@lru_cache(1)
def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    rope_scaling: dict | None = None,
):
    assert rope_scaling is None   # 断言语句，用来检查某个条件必须为真，如果 rope_scaling 不是 None，程序会抛出 AssertionError 并停止执行
    rotary_emb = RotaryEmbedding(head_size, rotary_dim, max_position, base)
    return rotary_emb
