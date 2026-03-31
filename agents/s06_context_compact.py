#!/usr/bin/env python3
# 功能模块：上下文压缩 —— 通过分层压缩机制维持长会话可持续运行
"""
s06_context_compact.py - Context Compact 示例

本示例演示一个三层压缩流水线，用来解决长会话中的上下文膨胀问题。

核心目标是：
在不完全丢失历史信息的前提下，尽量减少上下文占用，让 agent 能在超长会话中持续工作。

整体思路分为三层：
1. 每轮都执行轻量压缩：把较早的工具结果替换为短占位符
2. 当上下文估算 token 超阈值时：自动保存完整转录，并生成摘要替换整段历史
3. 当模型主动调用 compact 工具时：立即触发一次人工请求的压缩

    Every turn:
    +------------------+
    | Tool call result |
    +------------------+
            |
            v
    [Layer 1: micro_compact]        (silent, every turn)
      Replace tool_result content older than last 3
      with "[Previous: used {tool_name}]"
            |
            v
    [Check: tokens > 50000?]
       |               |
       no              yes
       |               |
       v               v
    continue    [Layer 2: auto_compact]
                  Save full transcript to .transcripts/
                  Ask LLM to summarize conversation.
                  Replace all messages with [summary].
                        |
                        v
                [Layer 3: compact tool]
                  Model calls compact -> immediate summarization.
                  Same as auto, triggered manually.

关键结论：「只要遗忘是有策略的，agent 就能在超长会话里持续工作。」
"""

import json
import os
import subprocess
import time
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

# 加载环境变量，允许本地 .env 覆盖已有配置，便于调试模型和代理参数
load_dotenv(override=True)

# 如果配置了自定义 API 地址，则移除默认认证变量，避免认证冲突
if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

# 当前工作目录既是文件操作根目录，也是转录文件保存位置的基础路径
WORKDIR = Path.cwd()
# 初始化 Anthropic 客户端，可通过环境变量接入自定义 base_url
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
# 当前使用的模型 ID
MODEL = os.environ["MODEL_ID"]

# 主系统提示词保持极简，只强调 agent 的基本职责
SYSTEM = f"You are a coding agent at {WORKDIR}. Use tools to solve tasks."

# 自动压缩阈值：当估算 token 超过该值时触发 Layer 2 压缩
THRESHOLD = 50000
# 历史转录文件保存目录
TRANSCRIPT_DIR = WORKDIR / ".transcripts"
# 微压缩时保留最近多少个完整 tool_result，不替换为占位符
KEEP_RECENT = 3


def estimate_tokens(messages: list) -> int:
    """
    粗略估算消息列表的 token 数量。

    这里使用一个非常简单的近似规则：约 4 个字符视作 1 个 token。
    它不精确，但足够用于决定是否需要触发自动压缩。
    """
    return len(str(messages)) // 4


# -- Layer 1：micro_compact，轻量替换较早的工具结果 --
def micro_compact(messages: list) -> list:
    """
    对旧的 tool_result 做轻量压缩。

    策略是：
    - 找出历史中的所有 tool_result
    - 保留最近 KEEP_RECENT 个完整结果
    - 将更早、且内容较长的结果替换为简短占位符

    这样做不会改变整体对话结构，但可以显著减少旧工具输出占用的上下文空间。
    """
    # 收集所有 tool_result 的位置和内容，便于后续统一处理
    tool_results = []
    for msg_idx, msg in enumerate(messages):
        if msg["role"] == "user" and isinstance(msg.get("content"), list):
            for part_idx, part in enumerate(msg["content"]):
                if isinstance(part, dict) and part.get("type") == "tool_result":
                    tool_results.append((msg_idx, part_idx, part))
    if len(tool_results) <= KEEP_RECENT:
        return messages
    # 通过 tool_use_id 反查对应的工具名，便于占位符仍保留“曾经调用过什么工具”的信息
    tool_name_map = {}
    for msg in messages:
        if msg["role"] == "assistant":
            content = msg.get("content", [])
            if isinstance(content, list):
                for block in content:
                    if hasattr(block, "type") and block.type == "tool_use":
                        tool_name_map[block.id] = block.name
    # 除最近 KEEP_RECENT 个外，其余较早结果都视作可压缩对象
    to_clear = tool_results[:-KEEP_RECENT]
    for _, _, result in to_clear:
        # 只替换内容较长的结果；短结果保留原文，以免压缩收益过低
        if isinstance(result.get("content"), str) and len(result["content"]) > 100:
            tool_id = result.get("tool_use_id", "")
            tool_name = tool_name_map.get(tool_id, "unknown")
            result["content"] = f"[Previous: used {tool_name}]"
    return messages


# -- Layer 2：auto_compact，保存完整转录并用摘要替换历史 --
def auto_compact(messages: list) -> list:
    """
    执行一次完整压缩：
    1. 先把当前完整消息历史保存到磁盘
    2. 再请模型生成一段“延续会话所需的摘要”
    3. 最后用少量摘要消息替换原始大历史

    这样既保住了完整审计记录，也让运行中的上下文重新变短。
    """
    # 先把完整会话写入 .transcripts 目录，避免压缩后历史不可追溯
    TRANSCRIPT_DIR.mkdir(exist_ok=True)
    transcript_path = TRANSCRIPT_DIR / f"transcript_{int(time.time())}.jsonl"
    with open(transcript_path, "w") as f:
        for msg in messages:
            f.write(json.dumps(msg, default=str) + "\n")
    print(f"[transcript saved: {transcript_path}]")
    # 将当前消息历史转成文本，请模型生成一个可用于“继续工作”的简短摘要
    conversation_text = json.dumps(messages, default=str)[:80000]
    response = client.messages.create(
        model=MODEL,
        messages=[{"role": "user", "content":
            "Summarize this conversation for continuity. Include: "
            "1) What was accomplished, 2) Current state, 3) Key decisions made. "
            "Be concise but preserve critical details.\n\n" + conversation_text}],
        max_tokens=2000,
    )
    summary = response.content[0].text
    # 返回替换后的最小上下文：
    # 一条 user 消息保存压缩说明和摘要，一条 assistant 消息确认已接收上下文
    return [
        {"role": "user", "content": f"[Conversation compressed. Transcript: {transcript_path}]\n\n{summary}"},
        {"role": "assistant", "content": "Understood. I have the context from the summary. Continuing."},
    ]


# -- 工具实现区 --
def safe_path(p: str) -> Path:
    """
    将相对路径解析到工作区内，并阻止路径逃逸。
    """
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path

def run_bash(command: str) -> str:
    """
    在工作目录执行 shell 命令，并统一返回文本输出。
    """
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked"
    try:
        # 捕获命令标准输出和标准错误，并限制执行超时
        r = subprocess.run(command, shell=True, cwd=WORKDIR,
                           capture_output=True, text=True, timeout=120)
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"

def run_read(path: str, limit: int = None) -> str:
    """
    读取文本文件内容，可选限制返回的最大行数。
    """
    try:
        lines = safe_path(path).read_text().splitlines()
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more)"]
        return "\n".join(lines)[:50000]
    except Exception as e:
        return f"Error: {e}"

def run_write(path: str, content: str) -> str:
    """
    将文本写入文件，如父目录不存在则自动创建。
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
    在目标文件中查找旧文本，并仅替换第一处匹配。
    """
    try:
        fp = safe_path(path)
        content = fp.read_text()
        # 找不到旧文本时明确返回错误，避免静默失败
        if old_text not in content:
            return f"Error: Text not found in {path}"
        fp.write_text(content.replace(old_text, new_text, 1))
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"


# 工具分发表。
# 其中 compact 是一个特殊工具，本身不负责压缩逻辑，只负责表达“模型请求立即压缩”。
TOOL_HANDLERS = {
    "bash":       lambda **kw: run_bash(kw["command"]),
    "read_file":  lambda **kw: run_read(kw["path"], kw.get("limit")),
    "write_file": lambda **kw: run_write(kw["path"], kw["content"]),
    "edit_file":  lambda **kw: run_edit(kw["path"], kw["old_text"], kw["new_text"]),
    "compact":    lambda **kw: "Manual compression requested.",
}

# 提供给模型的工具定义。
# compact 工具允许模型在觉得上下文已经冗长时主动要求压缩。
TOOLS = [
    {"name": "bash", "description": "Run a shell command.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "read_file", "description": "Read file contents.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}},
    {"name": "write_file", "description": "Write content to file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    {"name": "edit_file", "description": "Replace exact text in file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]}},
    {"name": "compact", "description": "Trigger manual conversation compression.",
     "input_schema": {"type": "object", "properties": {"focus": {"type": "string", "description": "What to preserve in the summary"}}}},
]


def agent_loop(messages: list):
    """
    支持三层压缩机制的主循环。

    执行顺序为：
    1. 每轮调用模型前先做 Layer 1 微压缩
    2. 若 token 估算超阈值，则执行 Layer 2 自动压缩
    3. 调用模型，处理普通工具结果
    4. 若模型主动调用 compact 工具，则在本轮结束后执行 Layer 3 手动压缩
    """
    while True:
        # Layer 1：每次调用模型前都先做一次轻量压缩
        micro_compact(messages)
        # Layer 2：若消息体积超过阈值，则自动压缩整段历史
        if estimate_tokens(messages) > THRESHOLD:
            print("[auto_compact triggered]")
            messages[:] = auto_compact(messages)
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages,
            tools=TOOLS, max_tokens=8000,
        )
        # 保存模型本轮输出，保证上下文连续
        messages.append({"role": "assistant", "content": response.content})
        # 如果模型未请求工具，则本轮任务结束
        if response.stop_reason != "tool_use":
            return
        results = []
        # 标记本轮是否触发了手动压缩请求
        manual_compact = False
        for block in response.content:
            if block.type == "tool_use":
                if block.name == "compact":
                    # compact 工具本轮只做“请求登记”，真正压缩在本轮工具结果回传后执行
                    manual_compact = True
                    output = "Compressing..."
                else:
                    handler = TOOL_HANDLERS.get(block.name)
                    try:
                        # 普通工具走标准分发流程
                        output = handler(**block.input) if handler else f"Unknown tool: {block.name}"
                    except Exception as e:
                        output = f"Error: {e}"
                # 在终端打印本轮工具调用摘要
                print(f"> {block.name}: {str(output)[:200]}")
                # 将工具结果按规范包装为 tool_result，回送给模型
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": str(output)})
        # 将本轮工具结果作为用户消息追加，驱动下一轮推理
        messages.append({"role": "user", "content": results})
        # Layer 3：如果模型本轮主动调用了 compact，则立即压缩当前上下文
        if manual_compact:
            print("[manual compact]")
            messages[:] = auto_compact(messages)


if __name__ == "__main__":
    # 完整对话历史，支持多轮连续交互
    history = []
    while True:
        try:
            # 读取终端输入，提示符中的 s06 对应当前示例编号
            query = input("\033[36ms06 >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            # 支持 Ctrl+D / Ctrl+C 优雅退出
            break
        # 输入空行、q 或 exit 时结束交互
        if query.strip().lower() in ("q", "exit", ""):
            break
        # 将用户输入加入历史，然后启动 agent 循环
        history.append({"role": "user", "content": query})
        agent_loop(history)
        # 从最后一条 assistant 消息中提取文本块打印到终端
        response_content = history[-1]["content"]
        if isinstance(response_content, list):
            for block in response_content:
                if hasattr(block, "text"):
                    print(block.text)
        # 每轮结束补一个空行，方便阅读
        print()
