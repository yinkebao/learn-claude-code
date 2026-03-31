#!/usr/bin/env python3
# 功能模块：Todo 规划 —— 让模型在执行多步任务时持续维护自己的任务清单
"""
s03_todo_write.py - TodoWrite 示例

本示例在前面的 agent 循环基础上新增了一个 `todo` 工具。
模型可以通过该工具维护结构化的任务列表，从而把“计划”和“执行进度”
显式写入会话状态中。

当模型连续多轮没有更新 todo 时，程序会自动插入 reminder，
提醒模型同步当前任务进展，避免任务列表长期失真。

    +----------+      +-------+      +---------+
    |   User   | ---> |  LLM  | ---> | Tools   |
    |  prompt  |      |       |      | + todo  |
    +----------+      +---+---+      +----+----+
                          ^               |
                          |   tool_result |
                          +---------------+
                                |
                    +-----------+-----------+
                    | TodoManager state     |
                    | [ ] task A            |
                    | [>] task B <- doing   |
                    | [x] task C            |
                    +-----------------------+
                                |
                    if rounds_since_todo >= 3:
                      inject <reminder>

关键结论：「模型不仅能自己追踪任务进度，而且这些进度对外部也是可见的。」
"""

import os
import subprocess
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

# 加载环境变量，允许本地 .env 覆盖已有配置，便于开发调试
load_dotenv(override=True)

# 如果使用了自定义 API 地址，则移除默认认证变量，避免认证头冲突
if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

# 当前工作目录同时作为 agent 可操作的工作区根目录
WORKDIR = Path.cwd()
# 初始化 Anthropic 客户端，支持从环境变量读取自定义 base_url
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
# 从环境变量中读取模型名称/ID
MODEL = os.environ["MODEL_ID"]

# 系统提示词要求模型：
# 1. 面对多步任务时优先调用 todo 工具做规划
# 2. 开始执行前先标记 in_progress
# 3. 完成后及时标记 completed
# 4. 尽量少空谈，多用工具完成任务
SYSTEM = f"""You are a coding agent at {WORKDIR}.
Use the todo tool to plan multi-step tasks. Mark in_progress before starting, completed when done.
Prefer tools over prose."""


# -- TodoManager：由模型维护的结构化任务状态 --
class TodoManager:
    """管理 todo 列表的校验、更新与渲染。"""

    def __init__(self):
        # 保存当前任务项列表，每项包含 id、text、status 三个字段
        self.items = []

    def update(self, items: list) -> str:
        """
        校验并更新任务列表。

        约束规则：
        1. 最多 20 个任务，防止上下文被过长列表占满
        2. 每个任务必须包含非空文本
        3. 状态仅允许 pending / in_progress / completed
        4. 任意时刻最多只能有一个 in_progress
        """
        if len(items) > 20:
            raise ValueError("Max 20 todos allowed")
        validated = []
        # 记录当前处于执行中的任务数量，用于保证同一时刻只有一个任务在做
        in_progress_count = 0
        for i, item in enumerate(items):
            # 对模型传入的数据做规范化处理，避免 None、数字等类型污染状态
            text = str(item.get("text", "")).strip()
            status = str(item.get("status", "pending")).lower()
            item_id = str(item.get("id", str(i + 1)))
            # text 为空时直接报错，强制模型提供清晰任务描述
            if not text:
                raise ValueError(f"Item {item_id}: text required")
            # status 不在允许范围内则拒绝更新
            if status not in ("pending", "in_progress", "completed"):
                raise ValueError(f"Item {item_id}: invalid status '{status}'")
            if status == "in_progress":
                in_progress_count += 1
            # 保存校验后的标准化结果，避免脏数据进入全局状态
            validated.append({"id": item_id, "text": text, "status": status})
        if in_progress_count > 1:
            raise ValueError("Only one task can be in_progress at a time")
        # 仅当全部校验通过后才替换当前任务列表，保证状态一致性
        self.items = validated
        return self.render()

    def render(self) -> str:
        """将当前任务列表渲染为适合打印/回传给模型的文本格式。"""
        if not self.items:
            return "No todos."
        lines = []
        for item in self.items:
            # 不同状态映射为不同的视觉标记，便于快速查看进度
            marker = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}[item["status"]]
            lines.append(f"{marker} #{item['id']}: {item['text']}")
        # 统计已完成数量，附在末尾作为总进度摘要
        done = sum(1 for t in self.items if t["status"] == "completed")
        lines.append(f"\n({done}/{len(self.items)} completed)")
        return "\n".join(lines)


# 全局唯一 Todo 管理器实例，整个会话共享同一份任务状态
TODO = TodoManager()


# -- 工具实现区 --
def safe_path(p: str) -> Path:
    """
    将相对路径解析到工作区内，并阻止路径逃逸。

    例如：
    - 合法：src/main.py
    - 非法：../../etc/passwd
    """
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path

def run_bash(command: str) -> str:
    """
    执行 shell 命令。

    为降低风险，内置了极简危险命令拦截，并设置了 120 秒超时。
    返回值统一为字符串，便于直接作为 tool_result 传回模型。
    """
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked"
    try:
        # 在工作区目录内执行命令，同时捕获标准输出和标准错误
        r = subprocess.run(command, shell=True, cwd=WORKDIR,
                           capture_output=True, text=True, timeout=120)
        # 合并 stdout/stderr，避免模型漏看错误信息
        out = (r.stdout + r.stderr).strip()
        # 限制最大返回长度，防止单次命令输出过大
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"

def run_read(path: str, limit: int = None) -> str:
    """
    读取文件内容，可选限制最多返回的行数。
    """
    try:
        lines = safe_path(path).read_text().splitlines()
        # limit 生效时，仅返回前若干行，并附上剩余行数提示
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more)"]
        return "\n".join(lines)[:50000]
    except Exception as e:
        return f"Error: {e}"

def run_write(path: str, content: str) -> str:
    """
    将文本内容写入文件，若父目录不存在则自动创建。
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
    在目标文件中查找旧文本，并只替换第一处匹配。
    这样可以降低误改多个相同片段的风险。
    """
    try:
        fp = safe_path(path)
        content = fp.read_text()
        # 没找到目标文本时显式报错，避免“编辑成功但其实没改到”
        if old_text not in content:
            return f"Error: Text not found in {path}"
        fp.write_text(content.replace(old_text, new_text, 1))
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"


# 工具名到本地处理函数的映射表。
# 模型返回工具调用后，程序通过这里完成实际分发。
TOOL_HANDLERS = {
    "bash":       lambda **kw: run_bash(kw["command"]),
    "read_file":  lambda **kw: run_read(kw["path"], kw.get("limit")),
    "write_file": lambda **kw: run_write(kw["path"], kw["content"]),
    "edit_file":  lambda **kw: run_edit(kw["path"], kw["old_text"], kw["new_text"]),
    "todo":       lambda **kw: TODO.update(kw["items"]),
}

# 传给模型的工具定义。这里描述了工具名称、用途和参数结构，
# 模型会基于这些 schema 决定何时以及如何调用工具。
TOOLS = [
    {"name": "bash", "description": "Run a shell command.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "read_file", "description": "Read file contents.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}},
    {"name": "write_file", "description": "Write content to file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    {"name": "edit_file", "description": "Replace exact text in file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]}},
    {"name": "todo", "description": "Update task list. Track progress on multi-step tasks.",
     "input_schema": {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "text": {"type": "string"}, "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}}, "required": ["id", "text", "status"]}}}, "required": ["items"]}},
]


# -- 带 reminder 注入能力的 Agent 主循环 --
def agent_loop(messages: list):
    """
    持续调用模型，直到模型不再请求工具。

    除了常规的“模型 -> 工具 -> tool_result -> 模型”循环外，
    这里额外维护了一个 rounds_since_todo 计数器：
    - 如果模型多轮都没有调用 todo 工具
    - 程序就自动插入一条提醒文本
    - 督促模型更新任务列表
    """
    # 距离上一次使用 todo 工具已经过了多少轮
    rounds_since_todo = 0
    while True:
        # reminder 会在下面与 tool_result 一起注入到下一轮用户消息中
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages,
            tools=TOOLS, max_tokens=8000,
        )
        # 将模型输出完整追加到历史，便于后续上下文连续
        messages.append({"role": "assistant", "content": response.content})
        # 如果模型这轮没有再请求工具，说明当前任务回合结束
        if response.stop_reason != "tool_use":
            return
        results = []
        # 标记本轮是否调用过 todo，用于更新 reminder 计数器
        used_todo = False
        for block in response.content:
            if block.type == "tool_use":
                handler = TOOL_HANDLERS.get(block.name)
                try:
                    # 若存在处理器则执行，否则返回未知工具错误
                    output = handler(**block.input) if handler else f"Unknown tool: {block.name}"
                except Exception as e:
                    # 捕获工具执行异常，转成字符串回传给模型，避免循环崩掉
                    output = f"Error: {e}"
                # 在终端打印工具调用摘要，方便人工观察执行过程
                print(f"> {block.name}: {str(output)[:200]}")
                # Anthropic 约定的工具返回结构：用 tool_use_id 与原始调用关联
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": str(output)})
                if block.name == "todo":
                    used_todo = True
        # 只要本轮更新了 todo，就把计数器清零；否则计数加一
        rounds_since_todo = 0 if used_todo else rounds_since_todo + 1
        # 连续三轮没更新 todo，主动插入提醒，督促模型同步进度
        if rounds_since_todo >= 3:
            results.insert(0, {"type": "text", "text": "<reminder>Update your todos.</reminder>"})
        # 将工具结果作为“用户消息”送回模型，驱动下一轮推理
        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    # 会话历史列表：记录用户输入、模型回复、工具结果等完整上下文
    history = []
    while True:
        try:
            # 读取用户输入，使用带颜色的提示符区分不同示例程序
            query = input("\033[36ms03 >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            # 支持 Ctrl+D / Ctrl+C 直接退出
            break
        # 输入空行、q 或 exit 时退出交互循环
        if query.strip().lower() in ("q", "exit", ""):
            break
        # 先把用户输入放入历史，再交给 agent 循环处理
        history.append({"role": "user", "content": query})
        agent_loop(history)
        # 最后一条 assistant 消息通常是文本块列表，这里将其中的文本打印出来
        response_content = history[-1]["content"]
        if isinstance(response_content, list):
            for block in response_content:
                if hasattr(block, "text"):
                    print(block.text)
        # 每轮回答后补一个空行，增强终端可读性
        print()
