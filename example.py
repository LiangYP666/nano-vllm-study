import os
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    path = os.path.expanduser("/home/lyp/workspace/nano-vllm/huggingface/Qwen3-0.6B")   # 将波浪号~扩展为用户主目录的绝对路径，设置模型路径为~/huggingface/Qwen3-0.6B/
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=False)   # 从指定路径加载分词器，use_fast=False表示使用Python实现的分词器而非Rust实现的快速分词器

    # enforce_eager=True：强制使用eager模式而非图编译模式
    # tensor_parallel_size=1：张量并行大小设为1，表示不使用张量并行
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)

    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,   # 这个参数确保模型知道应该从哪里开始生成新的回复
        )
        for prompt in prompts
    ]
    outputs = llm.generate(prompts, sampling_params)

    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")


if __name__ == "__main__":
    main()
