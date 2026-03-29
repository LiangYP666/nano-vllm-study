import torch
from torch import nn
import torch.nn.functional as F


class SiluAndMul(nn.Module):

    def __init__(self):
        super().__init__()

    @torch.compile   # PyTorch 2.0+ 引入的编译优化功能，可以将 Python 代码编译为更高效的执行形式
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, y = x.chunk(2, -1)
        return F.silu(x) * y
    
    """
    将输入张量 x 沿着最后一个维度（-1 表示最后一个维度）分割成两个相等的部分。
    chunk(2, -1) 会将张量在最后一个维度上平均分成2块，分别赋值给变量 x 和 y
    
    如果输入张量形状是 [batch_size, seq_len, hidden_dim]，那么分割后每个部分的形状都是 [batch_size, seq_len, hidden_dim//2]

    对第一部分 x 应用 SiLU（Sigmoid Linear Unit）激活函数，然后与第二部分 y 进行逐元素相乘，最后返回结果

    SiLU（也称为 Swish）是一种平滑的激活函数：SiLU(x) = x * sigmoid(x)
    相比 ReLU，它在负值区域也有梯度，避免了"死神经元"问题
    在许多现代大语言模型中表现优异

    分组激活的设计思想：
    将输入通道分成两半，一半经过激活函数，另一半保持原样
    这种设计类似于 GLU（Gated Linear Unit）的变体
    通过门控机制（gating mechanism）来控制信息流，提高模型的表达能力

    假设在一个 Transformer 层中，线性变换后的输出维度是 4d，通过 SiluAndMul 激活后，实际上实现了：
    前 2d 维度经过 SiLU 激活
    后 2d 维度作为门控信号
    最终输出 2d 维度的激活结果
    """
