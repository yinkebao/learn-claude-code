#!/usr/bin/env python3
# 功能模块：工具调度 —— 扩展模型的能力边界
"""
s02_tool_use.py - 工具使用示例

本文件在 s01 的 agent 循环基础上，新增了工具支持。
核心 agent 循环逻辑保持不变，只是向 API 请求中加入了 tools 数组，
并通过一个调度映射表将工具调用路由到对应的本地函数。

    +----------+      +-------+      +------------------+
    |   User   | ---> |  LLM  | ---> | Tool Dispatch    |
    |  prompt  |      |       |      | {                |
    +----------+      +---+---+      |   bash: run_bash |
                          ^          |   read: run_read |
                          |          |   write: run_wr  |
                          +----------+   edit: run_edit |
                          tool_result| }                |
                                     +------------------+

关键结论：「循环本身完全没有变化，只是添加了工具。」
"""

import os
import subprocess
import json
import locale
import sys
from pathlib import Path
from pprint import pprint
from rich.console import Console

from anthropic import Anthropic
from dotenv import load_dotenv

# 加载 .env 文件中的环境变量，override=True 表示覆盖已有的同名环境变量
load_dotenv(override=True)

console = Console()

# 如果设置了自定义的 API 基础地址，则移除 AUTH_TOKEN（避免与自定义认证冲突）
if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

# 将当前工作目录作为 agent 的工作根目录
WORKDIR = Path.cwd()

# 初始化 Anthropic 客户端，支持自定义 base_url（用于代理或私有部署）
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))

# 从环境变量中读取模型 ID
MODEL = os.environ["MODEL_ID"]

# 系统提示词：告知模型当前工作目录，要求其直接行动，不要空泛解释
SYSTEM = f"You are a coding agent at {WORKDIR}. Use tools to solve tasks. Act, don't explain."
PROMPT = "\033[36ms02 >> \033[0m"


def safe_path(p: str) -> Path:
    """
    安全路径解析：将相对路径转换为绝对路径，并确保其不会逃逸出工作目录。
    
    :param p: 用户或模型提供的文件路径（相对路径）
    :return: 经过校验的绝对 Path 对象
    :raises ValueError: 如果路径逃逸出工作目录，则抛出异常
    """
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path


def run_bash(command: str) -> str:
    """
    执行 Shell 命令，并返回命令的标准输出与标准错误合并结果。
    
    内置危险命令拦截机制，防止模型执行破坏性操作。
    执行超时限制为 120 秒。
    
    :param command: 要执行的 Shell 命令字符串
    :return: 命令输出（最多 50000 字符），超时或拦截时返回错误信息
    """
    # 危险命令黑名单，匹配到任意一项则直接拒绝执行
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked"
    try:
        r = subprocess.run(command, shell=True, cwd=WORKDIR,
                           capture_output=True, text=True, timeout=120)
        # 合并 stdout 和 stderr，去除首尾空白
        out = (r.stdout + r.stderr).strip()
        # 限制返回内容长度，避免超出上下文窗口
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"


def run_read(path: str, limit: int = None) -> str:
    """
    读取指定文件的文本内容。
    
    :param path: 文件相对路径
    :param limit: 可选，限制最多读取的行数
    :return: 文件内容字符串（最多 50000 字符），读取失败时返回错误信息
    """
    try:
        text = safe_path(path).read_text()
        lines = text.splitlines()
        # 如果指定了行数限制，则截断并附加省略提示
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)[:50000]
    except Exception as e:
        return f"Error: {e}"


def run_write(path: str, content: str) -> str:
    """
    将指定内容写入文件（覆盖写入）。
    如果目标目录不存在，会自动创建。
    
    :param path: 目标文件相对路径
    :param content: 要写入的文本内容
    :return: 写入成功提示，失败时返回错误信息
    """
    try:
        fp = safe_path(path)
        # 自动创建父级目录（如有需要）
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content)
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error: {e}"


def run_edit(path: str, old_text: str, new_text: str) -> str:
    """
    在文件中查找指定旧文本，并将其替换为新文本（仅替换第一处匹配）。
    
    :param path: 目标文件相对路径
    :param old_text: 需要被替换的原始文本
    :param new_text: 替换后的新文本
    :return: 编辑成功提示，失败时返回错误信息
    """
    try:
        fp = safe_path(path)
        content = fp.read_text()
        # 如果文件中不存在目标文本，返回错误而不是静默失败
        if old_text not in content:
            return f"Error: Text not found in {path}"
        # 只替换第一处匹配，避免意外修改其他位置
        fp.write_text(content.replace(old_text, new_text, 1))
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"


# -- 工具调度映射表：将工具名称映射到对应的处理函数 --
# 使用 lambda 统一接口，将关键字参数解包后传入各处理函数
TOOL_HANDLERS = {
    "bash":       lambda **kw: run_bash(kw["command"]),
    "read_file":  lambda **kw: run_read(kw["path"], kw.get("limit")),
    "write_file": lambda **kw: run_write(kw["path"], kw["content"]),
    "edit_file":  lambda **kw: run_edit(kw["path"], kw["old_text"], kw["new_text"]),
}

# 工具定义列表：按照 Anthropic API 要求的格式声明每个工具的名称、描述和参数结构
TOOLS = [
    # bash 工具：执行任意 Shell 命令
    {"name": "bash", "description": "Run a shell command.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    # read_file 工具：读取文件内容，支持可选的行数限制
    {"name": "read_file", "description": "Read file contents.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}},
    # write_file 工具：将内容写入文件（覆盖写）
    {"name": "write_file", "description": "Write content to file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    # edit_file 工具：在文件中精确替换指定文本片段
    {"name": "edit_file", "description": "Replace exact text in file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]}},
]


def agent_loop(messages: list):
    """
    核心 Agent 循环：持续与模型交互，直到模型不再发起工具调用为止。
    
    循环逻辑：
      1. 调用模型，获取响应
      2. 将模型响应追加到消息历史
      3. 若 stop_reason 不是 "tool_use"，说明模型已完成任务，退出循环
      4. 否则，遍历响应中的所有工具调用块，逐一执行对应工具
      5. 将所有工具执行结果作为 "tool_result" 消息追加到历史，继续下一轮循环
    
    :param messages: 消息历史列表（会被原地修改，追加新消息）
    """
    while True:
        console.print("use model:", MODEL, style="bold blue")
        console.print("request messages:", messages, style="bold cyan")
        # 向模型发送请求，携带完整消息历史和工具定义
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages,
            tools=TOOLS, max_tokens=8000,
        )
        console.print("Model response:", response.model_dump(), style="bold cyan")
        # 将模型的响应内容追加到消息历史（role: assistant）
        messages.append({"role": "assistant", "content": response.content})

        # 如果模型停止的原因不是工具调用，说明任务已完成，退出循环
        if response.stop_reason != "tool_use":
            return

        # 收集本轮所有工具调用的执行结果
        results = []
        for block in response.content:
            if block.type == "tool_use":
                # 从调度表中查找对应的工具处理函数
                handler = TOOL_HANDLERS.get(block.name)
                # 执行工具，若找不到处理函数则返回错误信息
                output = handler(**block.input) if handler else f"Unknown tool: {block.name}"
                # 打印工具调用摘要（截取前 200 字符，避免刷屏）
                print(f"> {block.name}: {output[:200]}")
                # 构造 tool_result 消息，与对应的工具调用 ID 绑定
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})

        # 将工具结果作为用户消息追加，触发模型下一轮推理
        messages.append({"role": "user", "content": results})


def read_user_query() -> str | None:
    """
    使用字节流读取用户输入，避免 input() 因终端编码与 Python stdin 编码不一致而抛出 UnicodeDecodeError。
    """
    print(PROMPT, end="", flush=True)

    try:
        raw = sys.stdin.buffer.readline()
    except KeyboardInterrupt:
        print()
        return None
    except OSError as e:
        console.print(f"读取输入失败: {e}", style="bold red")
        return None

    if raw == b"":
        print()
        return None

    raw = raw.rstrip(b"\r\n")
    encodings = []
    # 优先尝试 UTF-8，避免 UTF-8 字节被 gb18030/gbk 误解码成乱码。
    for encoding in ("utf-8", sys.stdin.encoding, locale.getpreferredencoding(False), "gb18030"):
        if encoding and encoding not in encodings:
            encodings.append(encoding)

    for encoding in encodings:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue

    console.print("检测到无法识别的终端输入编码，已使用替代字符解码。", style="yellow")
    fallback = sys.stdin.encoding or locale.getpreferredencoding(False) or "utf-8"
    return raw.decode(fallback, errors="replace")


if __name__ == "__main__":
    # 维护完整的对话历史，支持多轮连续对话
    history = []
    while True:
        try:
            query = read_user_query()
        except EOFError:
            break
        if query is None:
            break
        # 输入 q、exit 或空行时退出
        if query.strip().lower() in ("q", "exit", ""):
            break
        # 将用户输入追加到消息历史
        history.append({"role": "user", "content": query})
        # 启动 agent 循环，处理当前用户请求（可能涉及多轮工具调用）
        agent_loop(history)
        # 打印模型最终回复（从最后一条 assistant 消息中提取文本块）
        response_content = history[-1]["content"]
        if isinstance(response_content, list):
            for block in response_content:
                if hasattr(block, "text"):
                    print(block.text)
        print()
