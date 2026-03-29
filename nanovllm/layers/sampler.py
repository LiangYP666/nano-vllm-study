import torch
from torch import nn


class Sampler(nn.Module):

    def __init__(self):
        super().__init__()

    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))
        probs = torch.softmax(logits, dim=-1)   # [batch_size, vocab_size]

        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)

        return sample_tokens   #  [batch_size]
    
    """
    logits: 模型输出的原始分数（未归一化的概率），形状通常是 [batch_size, vocab_size]
    temperatures: 温度参数，用于控制采样时的随机性，形状通常是 [batch_size]
    
    .float(): 确保 logits 是 float 类型（避免精度问题）
    temperatures.unsqueeze(dim=1): 将温度张量从 [batch_size] 扩展为 [batch_size, 1]，以便后续广播操作
    .div_(): 原地除法操作，将每个 token 的 logits 除以其对应的温度值
    
    温度控制采样的随机性：
    温度 > 1: 增加随机性，概率分布更均匀
    温度 < 1: 减少随机性，概率分布更尖锐（更确定）
    温度 = 1: 保持原始分布

    dim=-1: 在最后一个维度（词汇表维度）上应用 softmax
    结果 probs 是一个概率分布，每个位置的值在 [0,1] 之间，且每行（每个样本）的概率和为 1

    
    next_token = categorical(probs)
    问题是 categorical 采样需要生成随机数，然后二分查找累积分布函数，计算开销不小。有没有更高效的方式？


    Gumbel-Max 技巧 来实现从离散分布中采样。让我分解这个复杂的表达式：
    torch.empty_like(probs): 创建一个与 probs 形状相同的空张量
    .exponential_(1): 原地填充指数分布的随机数（参数 λ=1）
    .clamp_min_(1e-10): 确保所有值至少为 1e-10，避免除零错误
    probs.div_(...): 将概率分布元素除以这些指数随机数
    .argmax(dim=-1): 在词汇表维度上找到最大值的索引
    这个操作是纯张量运算，可以被 torch.compile 融合成一个高效的 Kernel。

    
    Gumbel-Max 技巧的核心思想是：如果要从概率分布 P 中采样，可以等价地计算
    argmax(log(P_i) + Gumbel(0,1)) 而这里使用了一个等价的重参数化形式 argmax(P_i / Exp(1)) 其中 Exp(1) 是参数为1的指数分布
    


    数学性质：如果 G_i ~ Gumbel(0, 1)，那么 argmax(log(p_i) + G_i) 等价于从 Categorical(p) 采样
    而 Gumbel(0, 1) 分布可以通过 -log(Exp(1)) 生成。进一步简化，log(p_i) - log(Exp_i) 等价于 log(p_i / Exp_i)，取 argmax 等价于对 p_i / Exp_i 取 argmax
    所以最终的实现是：

    Softmax 得到概率
    除以 Exponential(1) 噪声
    取 argmax
    
    """
