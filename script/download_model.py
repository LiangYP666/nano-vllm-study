from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Qwen/Qwen3-0.6B",
    local_dir="~/huggingface/Qwen3-0.6B/",
    local_dir_use_symlinks=False
)

"""
local_dir_use_symlinks=False 参数控制如何在本地目录中存储从 Hugging Face Hub 下载的文件。

当设置为 False 时：

复制文件：下载的文件会被实际复制到 local_dir 指定的目录中
独立存储：每个模型都有自己的完整副本，不依赖于 HF 缓存目录
占用更多空间：每个模型都需要独立的存储空间
避免链接问题：不会出现符号链接失效的问题

如果设置为 True（默认值）：

使用符号链接：HF 会在标准缓存目录下载模型，然后在 local_dir 中创建指向缓存目录的符号链接
节省空间：多个项目可以共享同一个模型缓存
"""