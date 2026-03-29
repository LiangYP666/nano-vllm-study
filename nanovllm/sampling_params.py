from dataclasses import dataclass


@dataclass
class SamplingParams:
    temperature: float = 1.0
    max_tokens: int = 64       # 最大生成token数
    ignore_eos: bool = False   # 是否忽略结束符

    def __post_init__(self):
        assert self.temperature > 1e-10, "greedy sampling is not permitted"   # 确保温度值大于极小值，禁止贪婪采样（温度为0的情况)
"""
为什么禁止 temperature = 0（贪婪采样）？

除以零会产生 NaN
即使特殊处理，贪婪采样的计算图和温度采样不同，会导致 torch.compile 生成不同的 Kernel，影响 Graph 捕获
如果需要贪婪采样，可以设一个很小的温度（如 0.01），效果基本等价。

"""