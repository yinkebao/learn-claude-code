#!/usr/bin/env python3
# 功能模块：子 Agent 隔离 —— 用独立上下文执行子任务，保护主上下文清晰度
"""
s04_subagent.py - Subagent 示例

本示例演示如何给主 agent 增加一个 `task` 工具。
当主 agent 认为某个任务适合拆分出去时，可以启动一个“子 agent”。

子 agent 的特点：
1. 拥有全新的对话上下文 `messages=[]`
2. 与主 agent 共享同一个文件系统和工作目录
3. 可以使用一组受限工具完成自己的任务
4. 完成后只把最终摘要返回给主 agent

这样做的核心价值是：
把某个探索性或局部性任务放到独立上下文中执行，避免主上下文被大量中间步骤污染。

    Parent agent                     Subagent
    +------------------+             +------------------+
    | messages=[...]   |             | messages=[]      |  <-- fresh
    |                  |  dispatch   |                  |
    | tool: task       | ---------->| while tool_use:  |
    |   prompt="..."   |            |   call tools     |
    |   description="" |            |   append results |
    |                  |  summary   |                  |
    |   result = "..." | <--------- | return last text |
    +------------------+             +------------------+
              |
    Parent context stays clean.
    Subagent context is discarded.

关键结论：「只要执行流程被隔离，上下文隔离几乎就会自然成立。」
"""

import os
import subprocess
from pathlib import Path
from rich.console import Console

from anthropic import Anthropic
from dotenv import load_dotenv

# 加载本地环境变量，允许 .env 覆盖已有环境，便于切换模型或代理配置
load_dotenv(override=True)

console = Console()

# 如果配置了自定义的 Anthropic API 地址，移除默认认证变量，避免认证冲突
if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

# 当前工作目录既是文件操作根目录，也是系统提示词中的上下文位置
WORKDIR = Path.cwd()
# 初始化客户端，可根据环境变量决定是否走自定义 base_url
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
# 当前使用的模型名称/ID，从环境变量读取
MODEL = os.environ["MODEL_ID"]

# 主 agent 的系统提示词：允许它通过 task 工具把任务委派给子 agent
SYSTEM = f"You are a coding agent at {WORKDIR}. Use the task tool to delegate exploration or subtasks."
# 子 agent 的系统提示词：要求它完成具体任务，并最终只输出摘要结果
SUBAGENT_SYSTEM = f"You are a coding subagent at {WORKDIR}. Complete the given task, then summarize your findings."


# -- 主/子 agent 共用的基础工具实现 --
def safe_path(p: str) -> Path:
    """
    将传入路径规范化为工作区内的绝对路径，并阻止路径逃逸。
    """
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path

def run_bash(command: str) -> str:
    """
    在工作目录下执行 shell 命令。

    为降低风险：
    - 屏蔽少量显然危险的命令模式
    - 设置 120 秒超时
    - 统一返回字符串结果
    """
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked"
    try:
        # 在工作目录中执行命令，并捕获标准输出与标准错误
        r = subprocess.run(command, shell=True, cwd=WORKDIR,
                           capture_output=True, text=True, timeout=120)
        # 合并输出，便于模型同时看到正常信息和错误信息
        out = (r.stdout + r.stderr).strip()
        # 限制最大返回长度，避免超长输出污染上下文
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"

def run_read(path: str, limit: int = None) -> str:
    """
    读取文件内容，可通过 limit 控制最多返回的行数。
    """
    try:
        lines = safe_path(path).read_text().splitlines()
        # 如果指定了 limit，则截断输出并附带剩余行数提示
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more)"]
        return "\n".join(lines)[:50000]
    except Exception as e:
        return f"Error: {e}"

def run_write(path: str, content: str) -> str:
    """
    将文本内容写入指定文件，不存在的父目录会自动创建。
    """
    try:
        fp = safe_path(path)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content)
        return f"Wrote {len(content)} bytes"
    except Exception as e:
        return f"Error: {e}"

def run_edit(path: str, old_text: str, new_text: str) -> str:
    """
    在文件中查找旧文本，并仅替换第一处匹配内容。
    """
    try:
        fp = safe_path(path)
        content = fp.read_text()
        # 如果没找到目标文本，则明确报错，避免误以为编辑成功
        if old_text not in content:
            return f"Error: Text not found in {path}"
        fp.write_text(content.replace(old_text, new_text, 1))
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"


# 共用工具调度表：
# 无论是主 agent 还是子 agent，只要调用这些基础工具，都会通过这里路由到本地函数。
TOOL_HANDLERS = {
    "bash":       lambda **kw: run_bash(kw["command"]),
    "read_file":  lambda **kw: run_read(kw["path"], kw.get("limit")),
    "write_file": lambda **kw: run_write(kw["path"], kw["content"]),
    "edit_file":  lambda **kw: run_edit(kw["path"], kw["old_text"], kw["new_text"]),
}

# 子 agent 可用的工具集合：
# 这里只给它基础工具，不给 task，避免子 agent 继续递归创建新的子 agent。
CHILD_TOOLS = [
    {"name": "bash", "description": "Run a shell command.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "read_file", "description": "Read file contents.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}},
    {"name": "write_file", "description": "Write content to file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    {"name": "edit_file", "description": "Replace exact text in file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]}},
]


# -- 子 agent 执行逻辑：新上下文、受限工具、仅返回摘要 --
def run_subagent(prompt: str) -> str:
    # 子 agent 从全新的消息历史开始，只接收当前子任务提示词
    sub_messages = [{"role": "user", "content": prompt}]  # fresh context
    # 设置最大轮数，避免异常情况下无限循环
    for _ in range(30):  # safety limit
        console.print("use model:", MODEL, style="bold blue")
        console.print("request sub_messages:", sub_messages, style="bold cyan")
        response = client.messages.create(
            model=MODEL, system=SUBAGENT_SYSTEM, messages=sub_messages,
            tools=CHILD_TOOLS, max_tokens=8000,
        )
        console.print("Model response:", response.model_dump(), style="bold cyan")
        # 持续累积子 agent 自己的对话历史，但这份历史不会回流到主 agent
        sub_messages.append({"role": "assistant", "content": response.content})
        # 一旦模型不再请求工具，说明子任务已基本完成
        if response.stop_reason != "tool_use":
            break
        results = []
        for block in response.content:
            if block.type == "tool_use":
                handler = TOOL_HANDLERS.get(block.name)
                # 子 agent 的工具执行方式与主 agent 一致，但只允许调用 CHILD_TOOLS 中声明的工具
                output = handler(**block.input) if handler else f"Unknown tool: {block.name}"
                # 将工具结果作为 tool_result 送回子 agent，继续其内部推理
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": str(output)[:50000]})
        sub_messages.append({"role": "user", "content": results})
    # 只有最终文本摘要会返回给主 agent，中间上下文在此处被丢弃
    return "".join(b.text for b in response.content if hasattr(b, "text")) or "(no summary)"


# -- 主 agent 工具集合：基础工具 + task 分发器 --
PARENT_TOOLS = CHILD_TOOLS + [
    {"name": "task", "description": "Spawn a subagent with fresh context. It shares the filesystem but not conversation history.",
     "input_schema": {"type": "object", "properties": {"prompt": {"type": "string"}, "description": {"type": "string", "description": "Short description of the task"}}, "required": ["prompt"]}},
]


def agent_loop(messages: list):
    """
    主 agent 的循环逻辑。

    与普通工具循环相比，主要区别在于：
    - 当模型调用 task 工具时，不直接执行本地命令
    - 而是启动一个子 agent 去完成该子任务
    - 子 agent 返回的摘要再作为 task 的 tool_result 回传给主 agent
    """
    while True:
        console.print("use model:", MODEL, style="bold blue")
        console.print("request messages:", messages, style="bold cyan")
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages,
            tools=PARENT_TOOLS, max_tokens=8000,
        )
        console.print("Model response:", response.model_dump(), style="bold cyan")
        # 先记录主 agent 的原始回复，保证上下文完整
        messages.append({"role": "assistant", "content": response.content})
        # 如果没有工具调用，说明当前用户请求已经结束
        if response.stop_reason != "tool_use":
            return
        results = []
        for block in response.content:
            if block.type == "tool_use":
                if block.name == "task":
                    # 读取可选描述字段，用于在终端中显示更友好的任务摘要
                    desc = block.input.get("description", "subtask")
                    print(f"> task ({desc}): {block.input['prompt'][:80]}")
                    # 真正执行子任务的是 run_subagent，它返回的是“总结结果”而不是完整过程
                    output = run_subagent(block.input["prompt"])
                else:
                    handler = TOOL_HANDLERS.get(block.name)
                    output = handler(**block.input) if handler else f"Unknown tool: {block.name}"
                # 在终端打印本轮工具调用的简短结果，方便观察
                print(f"  {str(output)[:200]}")
                # 将 task 或普通工具的执行结果统一包装成 tool_result
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": str(output)})
        # 把本轮所有工具结果作为“用户消息”追加，驱动主 agent 进入下一轮
        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    # history 用于保存主 agent 的完整会话历史
    history = []
    while True:
        try:
            # 从终端读取用户输入，提示符中的 s04 表示当前示例编号
            query = input("\033[36ms04 >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            # 支持 Ctrl+D / Ctrl+C 优雅退出
            break
        # 输入空行、q 或 exit 时退出交互模式
        if query.strip().lower() in ("q", "exit", ""):
            break
        # 将用户请求放入上下文，然后启动主 agent 循环
        history.append({"role": "user", "content": query})
        agent_loop(history)
        # 从最后一条 assistant 消息中提取文本块并输出到终端
        response_content = history[-1]["content"]
        if isinstance(response_content, list):
            for block in response_content:
                if hasattr(block, "text"):
                    print(block.text)
        # 每轮结束后打印空行，提升终端阅读体验
        print()
