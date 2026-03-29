import os
from dataclasses import dataclass   #  从dataclasses模块导入dataclass装饰器
from transformers import AutoConfig


# 装饰器，它会自动为类生成一些特殊方法，如__init__、__repr__、__eq__等。使用@dataclass可以大大减少样板代码。
@dataclass
class Config:
    model: str
    max_num_batched_tokens: int = 16384   # 单步最大 token 数
    max_num_seqs: int = 512     # 最大并发请求数
    max_model_len: int = 4096   # 最大序列长度
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        assert self.max_num_batched_tokens >= self.max_model_len

"""
参数影响分析：

参数	                           影响
max_num_batched_tokens	          Prefill 吞吐上限，太大可能 OOM
max_num_seqs	                  并发度上限，影响 Decode 吞吐
max_model_len	                  决定 Graph 捕获时的 block_tables 大小
gpu_memory_utilization	          KV Cache 块数，太高容易 OOM
kvcache_block_size	              块粒度，影响缓存命中率和元数据开销
enforce_eager	                  调试用，关闭 Graph 便于排查问题

"""