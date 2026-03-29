import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open   # 从 safetensors 库导入安全打开函数，用于读取 safetensors 格式的模型文件



def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    """
    # 定义默认权重加载函数
    # param: nn.Parameter: 模型中的参数对象（需要被更新的权重）
    # loaded_weight: torch.Tensor: 从文件中加载的权重张量
    """
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str):
    """
    model: nn.Module: 要加载权重的 PyTorch 模型对象
    path: str: 包含 safetensors 权重文件的目录路径
    
    HuggingFace 的权重是分开的（q_proj、k_proj、v_proj），
    但我们的模型把它们合并成了 qkv_proj。加载时需要把分开的权重分别写入合并模块的对应位置。
    """
    # 尝试获取模型的 packed_modules_mapping 属性, 如果模型没有这个属性，返回空字典 {}, 这个映射用于处理特殊打包的模块（如将多个线性层打包成一个: 权重合并）
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})  
    
    for file in glob(os.path.join(path, "*.safetensors")):   # glob(...): 匹配所有符合条件的 safetensors 文件
        with safe_open(file, "pt", "cpu") as f:
            
            for weight_name in f.keys():  # 获取文件中所有权重的名称列表
                for k in packed_modules_mapping:
                    if k in weight_name:
                        v, shard_id = packed_modules_mapping[k]   # 从映射中获取对应的值：v（目标模块名）和 shard_id（分片标识）
                        
                        param_name = weight_name.replace(k, v)   # 将权重名称中的特殊标识 k 替换为目标模块名 v
                        param = model.get_parameter(param_name)  # 根据参数名从模型中获取对应的参数对象
                        weight_loader = getattr(param, "weight_loader")   # 获取参数的自定义 weight_loader 方法
                        weight_loader(param, f.get_tensor(weight_name), shard_id)   # f.get_tensor(weight_name): 从文件中读取指定名称的权重张量
                        break
                else:   # 表示权重名称不匹配任何打包模块，是普通权重
                    param = model.get_parameter(weight_name)   # 直接使用权重名称获取模型参数
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)   # 尝试获取参数的自定义 weight_loader, 如果没有，使用前面定义的 default_weight_loader 作为默认值
                    weight_loader(param, f.get_tensor(weight_name))


"""
safe_open(file, "pt", "cpu"): 以安全方式打开 safetensors 文件
file: 文件路径
"pt": 指定使用 PyTorch 后端
"cpu": 将张量加载到 CPU 上
as f: 将打开的文件对象赋值给 f



# 三个独立的线性层
self.q_proj = nn.Linear(hidden_size, hidden_size)
self.k_proj = nn.Linear(hidden_size, hidden_size)
self.v_proj = nn.Linear(hidden_size, hidden_size)

# 权重文件中的存储形式：
# - q_proj.weight: (hidden_size, hidden_size)
# - k_proj.weight: (hidden_size, hidden_size)
# - v_proj.weight: (hidden_size, hidden_size)

# 结构：[Q 的部分 (4096)] [K 的部分 (1024)] [V 的部分 (1024)]

假设 HuggingFace 下载的原始权重文件中有以下张量：
# 原始权重（分开存储）
model.layers.0.self_attn.q_proj.weight: (4096, 4096)
model.layers.0.self_attn.k_proj.weight: (1024, 4096)
model.layers.0.self_attn.v_proj.weight: (1024, 4096)

# 当加载到 model.layers.0.self_attn.qkv_proj 时：

packed_modules_mapping = {
    "q_proj": ("qkv_proj", "q"),    # q_proj → qkv_proj 的"q"分片
    "k_proj": ("qkv_proj", "k"),    # k_proj → qkv_proj 的"k"分片
    "v_proj": ("qkv_proj", "v"),    # v_proj → qkv_proj 的"v"分片
}



 第 1 轮：处理 q_proj.weight
weight_name = "model.layers.0.self_attn.q_proj.weight"
# 发现包含 "q_proj"，匹配成功
param_name = weight_name.replace("q_proj", "qkv_proj")
# param_name = "model.layers.0.self_attn.qkv_proj.weight"
param = model.get_parameter(param_name)
weight_loader = param.weight_loader  # QKVParallelLinear.weight_loader
weight_loader(param, q_weight_tensor, "q")  # 传入 shard_id="q"

# 在 QKVParallelLinear.weight_loader 内部：
# loaded_shard_id = "q"
# 计算位置：shard_offset = 0（Q 在最前面）
# shard_size = num_heads * head_size = 8 * 128 = 1024
# 将 q_weight 复制到 qkv_proj.weight 的前 1024 行


# 第 2 轮：处理 k_proj.weight
weight_name = "model.layers.0.self_attn.k_proj.weight"
# 发现包含 "k_proj"，匹配成功
param_name = weight_name.replace("k_proj", "qkv_proj")
weight_loader(param, k_weight_tensor, "k")  # 传入 shard_id="k"

# 在 QKVParallelLinear.weight_loader 内部：
# loaded_shard_id = "k"
# 计算位置：shard_offset = num_heads * head_size = 4096（K 在 Q 后面）
# shard_size = num_kv_heads * head_size = 1024
# 将 k_weight 复制到 qkv_proj.weight 的第 4096-5120 行


# 第 3 轮：处理 v_proj.weight
weight_name = "model.layers.0.self_attn.v_proj.weight"
weight_loader(param, v_weight_tensor, "v")  # 传入 shard_id="v"

# 在 QKVParallelLinear.weight_loader 内部：
# loaded_shard_id = "v"
# 计算位置：shard_offset = (num_heads + num_kv_heads) * head_size = 5120（V 在最后）
# 将 v_weight 复制到 qkv_proj.weight 的第 5120-6144 行




"""