
我来帮你详细说明如何在使用 uv 虚拟环境的情况下运行 Jupyter Notebook (.ipynb) 文件。

1. 安装必要的工具
首先确保你已经安装了 uv 和 Jupyter：

bash
# 如果还没有安装 uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# 安装 Jupyter Notebook 或 JupyterLab
uv tool install jupyterlab
# 或者
uv tool install notebook
2. 在项目中设置 uv 虚拟环境
进入你的项目目录并创建虚拟环境：

bash
cd /home/lyp/workspace/nano-vllm

# 创建虚拟环境并安装项目依赖
uv venv

# 安装项目依赖（根据 pyproject.toml）
uv pip install -e .
3. 安装 Jupyter 内核
为了让 Jupyter 能够使用你的 uv 虚拟环境中的 Python 解释器，需要安装 ipykernel：

bash
# 激活虚拟环境
source .venv/bin/activate

# 安装 ipykernel
uv pip install ipykernel

# 将当前虚拟环境注册为 Jupyter 内核
python -m ipykernel install --user --name=nano-vllm --display-name="nano-vllm"
4. 运行 Jupyter Notebook
现在你可以启动 Jupyter 并选择正确的内核：

bash
# 启动 JupyterLab（推荐）
jupyter lab

# 或者启动传统的 Jupyter Notebook
jupyter notebook
5. 在 VS Code 中使用
由于你使用的是 VS Code，也可以直接在 VS Code 中运行 .ipynb 文件：

方法一：使用 VS Code 的 Jupyter 扩展
确保已安装 Jupyter 扩展
打开 .ipynb 文件
点击右上角的 "Select Kernel"
选择你刚刚创建的 nano-vllm 内核
方法二：通过命令行在 VS Code 中启动
bash
# 在项目目录中
code .
然后在 VS Code 中打开 .ipynb 文件，选择正确的 Python 解释器（指向 .venv/bin/python）

6. 验证配置
创建一个简单的测试 notebook 来验证配置是否正确：

python
# 在 notebook cell 中运行
import sys
print(sys.executable)

# 应该显示类似：/home/lyp/workspace/nano-vllm/.venv/bin/python

# 测试导入项目模块
try:
    import nanovllm
    print("nano-vllm 成功导入！")
except ImportError as e:
    print(f"导入失败: {e}")
7. 常用命令总结
bash
# 激活虚拟环境
source .venv/bin/activate

# 停用虚拟环境
deactivate

# 查看已安装的 Jupyter 内核
jupyter kernelspec list

# 删除内核（如果需要重新配置）
jupyter kernelspec remove nano-vllm

# 在虚拟环境中安装额外的包
uv pip install package_name
故障排除
问题1：找不到 Jupyter 命令

确保已通过 uv tool install jupyterlab 安装
或者在激活的虚拟环境中安装：uv pip install jupyterlab
问题2：内核无法找到项目模块

确保在项目根目录下运行 Jupyter
确保已执行 uv pip install -e . 安装了可编辑版本的项目
问题3：VS Code 无法识别内核

在 VS Code 中按 Ctrl+Shift+P，输入 "Python: Select Interpreter"
选择 .venv/bin/python 路径
这样配置后，你就可以在 uv 虚拟环境中正常运行和开发 Jupyter Notebook 了。

梅
梅子黄时雨L
