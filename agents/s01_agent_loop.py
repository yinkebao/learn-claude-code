#!/usr/bin/env python3
# Harness: the loop -- the model's first connection to the real world.
"""
s01_agent_loop.py - The Agent Loop

The entire secret of an AI coding agent in one pattern:

    while stop_reason == "tool_use":
        response = LLM(messages, tools)
        execute tools
        append results

    +----------+      +-------+      +---------+
    |   User   | ---> |  LLM  | ---> |  Tool   |
    |  prompt  |      |       |      | execute |
    +----------+      +---+---+      +----+----+
                          ^               |
                          |   tool_result |
                          +---------------+
                          (loop continues)

This is the core loop: feed tool results back to the model
until the model decides to stop. Production agents layer
policy, hooks, and lifecycle controls on top.
"""

import os
import subprocess

from anthropic import Anthropic  # Anthropic 官方 SDK，用于调用 Claude 模型 API
from dotenv import load_dotenv  # 用于从 .env 文件加载环境变量

# 加载 .env 文件中的环境变量，override=True 表示覆盖已存在的同名环境变量
load_dotenv(override=True)

# 如果设置了自定义 API 地址（如代理），则移除默认的鉴权 Token，
# 防止与自定义鉴权方式冲突
if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

# 初始化 Anthropic 客户端，支持通过环境变量指定自定义 base_url（如本地代理）
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
# 从环境变量中读取要使用的模型 ID，例如 "claude-opus-4-5"
MODEL = os.environ["MODEL_ID"]

# 系统提示词：告诉模型它的身份和行为准则
# os.getcwd() 动态注入当前工作目录，让模型感知项目路径
SYSTEM = f"You are a coding agent at {os.getcwd()}. Use bash to solve tasks. Act, don't explain."

# -------------------------------------------------------------------------
# 工具定义列表：声明模型可以调用的工具
# 每个工具需要定义名称、描述和输入参数的 JSON Schema
# 此处只注册了一个 bash 工具，允许模型执行 Shell 命令
# -------------------------------------------------------------------------
TOOLS = [{
    "name": "bash",  # 工具名称，模型调用时使用此名称
    "description": "Run a shell command.",  # 工具描述，帮助模型理解何时使用该工具
    "input_schema": {
        "type": "object",
        "properties": {"command": {"type": "string"}},  # 唯一参数：要执行的 Shell 命令字符串
        "required": ["command"],  # command 为必填参数
    },
}]


def run_bash(command: str) -> str:
    """
    安全地执行 Shell 命令并返回输出结果。

    Args:
        command (str): 要执行的 Shell 命令字符串。

    Returns:
        str: 命令的标准输出与标准错误的合并结果；
             若无输出则返回 "(no output)"；
             若触发安全拦截或超时则返回对应错误信息。
    """
    # 危险命令黑名单：包含这些关键字的命令将被直接拦截，保护系统安全
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked"
    try:
        # 执行 Shell 命令：
        #   shell=True     允许使用管道、重定向等 Shell 语法
        #   cwd            指定执行目录为当前工作目录
        #   capture_output 同时捕获 stdout 和 stderr
        #   text=True      以字符串（而非字节）形式返回输出
        #   timeout=120    超过 120 秒自动终止，防止命令挂起
        r = subprocess.run(command, shell=True, cwd=os.getcwd(),
                           capture_output=True, text=True, timeout=120)
        # 合并标准输出和标准错误，去除首尾空白
        out = (r.stdout + r.stderr).strip()
        # 截断超长输出（最多 50000 字符），防止 token 爆炸；无输出时给出占位提示
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        # 命令执行超时，返回友好的错误提示
        return "Error: Timeout (120s)"


# -- The core pattern: a while loop that calls tools until the model stops --
def agent_loop(messages: list):
    """
    Agent 核心循环：持续调用 LLM，执行工具，直到模型不再请求工具调用为止。

    工作流程：
        1. 将当前对话历史（含工具结果）发送给模型；
        2. 将模型响应追加到对话历史；
        3. 若 stop_reason != tool_use，说明模型已完成任务，退出循环；
        4. 否则，依次执行模型请求的所有工具调用，收集结果；
        5. 将工具结果以 user 角色追加到对话历史，进入下一轮循环。

    Args:
        messages (list): 对话历史列表，格式符合 Anthropic Messages API 规范。
                         函数会直接修改此列表（in-place），调用方可获取完整历史。
    """
    while True:
        # 打印当前使用的模型名称，便于调试和日志追踪
        print(MODEL, "thinking...")
        print(messages)

        # 调用 Anthropic API 发送当前完整对话历史，获取模型响应
        # max_tokens=8000 限制单次响应的最大 token 数
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages,
            tools=TOOLS, max_tokens=8000,
        )

        # 将模型本轮响应以 "assistant" 角色追加到对话历史
        # response.content 可能包含文本块（TextBlock）和工具调用块（ToolUseBlock）
        messages.append({"role": "assistant", "content": response.content})

        # 检查停止原因：若不是 "tool_use"（如 "end_turn"），说明模型已完成回答，退出循环
        if response.stop_reason != "tool_use":
            return

        # 遍历模型响应中的所有内容块，找出工具调用请求并逐一执行
        results = []
        for block in response.content:
            if block.type == "tool_use":
                # 用黄色高亮打印即将执行的 Shell 命令（\033[33m=ANSI黄色，\033[0m=重置颜色）
                print(f"\033[33m$ {block.input['command']}\033[0m")
                # 执行 bash 命令，获取输出结果
                output = run_bash(block.input["command"])
                # 打印输出的前 200 个字符，避免终端刷屏
                print(output[:200])
                # 构造工具结果，tool_use_id 与请求一一对应，便于模型关联上下文
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": output})

        # 将本轮所有工具的执行结果以 user 角色追加到对话历史
        # 模型下一轮将读取这些结果，决定是否继续调用工具或给出最终答案
        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    # 对话历史列表，跨多轮用户输入共享，保持完整上下文
    history = []

    # 主交互循环：持续接收用户输入，直到用户主动退出
    while True:
        try:
            # 显示带青色提示符的输入框（\033[36m=青色，\033[0m=重置颜色）
            query = input("\033[36ms01 >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            # 捕获 Ctrl+D（EOF）或 Ctrl+C（中断），优雅退出
            break

        # 识别退出指令：输入 "q"、"exit" 或直接回车均视为退出
        if query.strip().lower() in ("q", "exit", ""):
            break

        # 将用户输入以 "user" 角色追加到对话历史
        history.append({"role": "user", "content": query})

        # 启动 Agent 循环，处理本轮用户请求（持续调用工具直到完成）
        agent_loop(history)

        # 取出 Agent 最后一轮的响应内容（history[-1] 为最新的 assistant 消息）
        response_content = history[-1]["content"]

        # response_content 可能是列表（包含多个内容块）或纯字符串
        if isinstance(response_content, list):
            for block in response_content:
                # 只打印文本类型的块（TextBlock 有 .text 属性），跳过工具调用块
                if hasattr(block, "text"):
                    print(block.text)

        # 打印空行，增加输出可读性
        print()
