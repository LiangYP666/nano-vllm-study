第一步：清理缓存和锁文件
强制 uv 忘记之前的 2.10.0 版本解析结果。
rm uv.lock
uv cache clean

第二步：重新同步
uv sync