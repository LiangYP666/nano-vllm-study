import torch
from torch import nn


"""
这里有一个优化：Residual 融合。

标准的 LayerNorm 是 y = norm(x + res)。在 Qwen3 的实现中，LayerNorm 层接收 (x, res)，返回 (normed_x, updated_res)。
这利用了 PyTorch 的 add_ 原地操作来减少显存开销和 Kernel 启动。

用了 torch.compile 装饰器。RMSNorm 是内存带宽受限的操作（Element-wise），编译后可以把加法、平方、均值、开方、乘法等操作融合成一个 Kernel，显著提升性能。
"""

class RMSNorm(nn.Module):

    def __init__(
        self,
        hidden_size: int,   #  输入张量的最后一个维度大小（特征维度）
        eps: float = 1e-6,
    ) -> None:
        
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))   # 可学习的缩放参数，初始化为全1向量, RMSNorm 不需要像传统 LayerNorm 那样学习偏置（bias）参数，只需要缩放参数


    @torch.compile
    def rms_forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        执行标准的 RMSNorm 前向传播
        计算输入张量的均方根并进行归一化

        保存原始数据类型（如 float16、bfloat16）
        转换为 float32 进行计算（提高数值精度）
        计算均方值：var = mean(x²) 沿最后一个维度
        计算归一化因子：1/sqrt(var + eps)
        原地乘法应用归一化：x *= rsqrt(var + eps)
        转回原始数据类型并应用可学习权重

        x, x^2 : [B, S, H]	B=批次, S=序列长度, H=隐藏维度
        var, rsqrt(var+eps) : [B, S, 1]	沿 H 维度聚合，keepdim 保持维度

        mul_ 中 rsqrt(var+eps) 广播为[B, S, H]

        """
        orig_dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)

        return x


    @torch.compile
    def add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        执行带残差连接的 RMSNorm 前向传播
        先将输入与残差相加，然后进行归一化
        返回归一化后的结果和残差连接的值
        """
        orig_dtype = x.dtype
        x = x.float().add_(residual.float())
        residual = x.to(orig_dtype)
        var = x.pow(2).mean(dim=-1, keepdim=True)
        x.mul_(torch.rsqrt(var + self.eps))
        x = x.to(orig_dtype).mul_(self.weight)
        return x, residual


    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self.rms_forward(x)
        else:
            return self.add_rms_forward(x, residual)
