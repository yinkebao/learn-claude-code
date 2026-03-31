#!/usr/bin/env python3
# 功能模块：按需加载技能 —— 让模型在需要时再装载领域知识，避免系统提示词膨胀
"""
s05_skill_loading.py - Skill Loading 示例

本示例演示一种“两层技能注入”机制，用来解决下面这个常见问题：
如果把所有领域知识、工具规范、工作流说明都直接塞进 system prompt，
提示词会越来越长、越来越贵，也会降低模型对当前任务的聚焦能力。

这里采用的策略是：
1. 第一层：只把技能名称和简短描述放进 system prompt
2. 第二层：当模型明确请求某个技能时，再把该技能的完整正文通过 tool_result 返回

    Layer 1 (cheap): skill names in system prompt (~100 tokens/skill)
    Layer 2 (on demand): full skill body in tool_result

    skills/
      pdf/
        SKILL.md          <-- frontmatter (name, description) + body
      code-review/
        SKILL.md

    System prompt:
    +--------------------------------------+
    | You are a coding agent.              |
    | Skills available:                    |
    |   - pdf: Process PDF files...        |  <-- Layer 1: metadata only
    |   - code-review: Review code...      |
    +--------------------------------------+

    When model calls load_skill("pdf"):
    +--------------------------------------+
    | tool_result:                         |
    | <skill>                              |
    |   Full PDF processing instructions   |  <-- Layer 2: full body
    |   Step 1: ...                        |
    |   Step 2: ...                        |
    | </skill>                             |
    +--------------------------------------+

关键结论：「不要把所有知识都放进 system prompt，应该按需加载。」
"""

import os
import re
import subprocess
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

# 加载本地环境变量，允许 .env 覆盖已有配置，便于在开发环境切换模型和代理
load_dotenv(override=True)

# 如果指定了自定义 Anthropic 地址，则移除默认认证变量，避免认证头冲突
if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

# 当前工作目录既是文件操作根目录，也是技能目录的相对基准位置
WORKDIR = Path.cwd()
# 初始化 Anthropic 客户端，可通过环境变量决定是否走自定义 base_url
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
# 当前模型 ID，从环境变量中读取
MODEL = os.environ["MODEL_ID"]
# 技能目录约定为工作区下的 skills/
SKILLS_DIR = WORKDIR / "skills"


# -- SkillLoader：扫描 skills/<name>/SKILL.md，并解析 frontmatter 元数据 --
class SkillLoader:
    """
    负责加载所有技能文件，并提供：
    1. 简短描述列表，用于 system prompt
    2. 技能完整正文，用于 load_skill 工具按需返回
    """

    def __init__(self, skills_dir: Path):
        # 技能根目录，例如：skills/pdf/SKILL.md
        self.skills_dir = skills_dir
        # 内存中的技能索引，key 为技能名，value 为元数据/正文/路径
        self.skills = {}
        # 初始化时一次性扫描目录，构建技能注册表
        self._load_all()

    def _load_all(self):
        """
        扫描技能目录下所有 SKILL.md 文件，并解析其 frontmatter 与正文。
        """
        if not self.skills_dir.exists():
            return
        for f in sorted(self.skills_dir.rglob("SKILL.md")):
            # 读取技能文件全文
            text = f.read_text()
            # frontmatter 负责承载 name/description/tags 等元数据
            meta, body = self._parse_frontmatter(text)
            # 若未显式声明 name，则退回到父目录名作为技能名
            name = meta.get("name", f.parent.name)
            # 保存技能元数据、正文和路径，供后续查询
            self.skills[name] = {"meta": meta, "body": body, "path": str(f)}

    def _parse_frontmatter(self, text: str) -> tuple:
        """
        解析位于 --- 和 --- 之间的 YAML 风格 frontmatter。

        这里的实现是一个轻量解析器，只支持最简单的 key: value 形式，
        适合演示“元数据 + 正文”这种最小技能格式。
        """
        # 使用正则拆分 frontmatter 和正文内容
        match = re.match(r"^---\n(.*?)\n---\n(.*)", text, re.DOTALL)
        if not match:
            # 若文件没有 frontmatter，则把全文视作正文，元数据为空
            return {}, text
        meta = {}
        for line in match.group(1).strip().splitlines():
            # 仅解析带冒号的简单键值对
            if ":" in line:
                key, val = line.split(":", 1)
                meta[key.strip()] = val.strip()
        return meta, match.group(2).strip()

    def get_descriptions(self) -> str:
        """
        第一层注入：生成技能名 + 简短描述列表，放入 system prompt。
        """
        if not self.skills:
            return "(no skills available)"
        lines = []
        for name, skill in self.skills.items():
            desc = skill["meta"].get("description", "No description")
            tags = skill["meta"].get("tags", "")
            # 每行代表一个技能，模型先看到的是这一层的轻量信息
            line = f"  - {name}: {desc}"
            if tags:
                # tags 只是附加信息，用于帮助模型快速判断技能适用范围
                line += f" [{tags}]"
            lines.append(line)
        return "\n".join(lines)

    def get_content(self, name: str) -> str:
        """
        第二层注入：根据技能名返回完整技能正文。

        返回值被包在 <skill> 标签中，方便模型明确识别这是一段技能内容。
        """
        skill = self.skills.get(name)
        if not skill:
            return f"Error: Unknown skill '{name}'. Available: {', '.join(self.skills.keys())}"
        return f"<skill name=\"{name}\">\n{skill['body']}\n</skill>"


# 全局技能加载器实例，在程序启动时就扫描一次技能目录
SKILL_LOADER = SkillLoader(SKILLS_DIR)

# 第一层：只把技能元数据注入 system prompt，保持提示词轻量
SYSTEM = f"""You are a coding agent at {WORKDIR}.
Use load_skill to access specialized knowledge before tackling unfamiliar topics.

Skills available:
{SKILL_LOADER.get_descriptions()}"""


# -- 工具实现区 --
def safe_path(p: str) -> Path:
    """
    将相对路径解析到工作区内，并阻止路径逃逸到工作区外。
    """
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path

def run_bash(command: str) -> str:
    """
    在工作目录下执行 shell 命令，并统一返回字符串结果。
    """
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked"
    try:
        # 在工作区内执行命令，捕获 stdout/stderr，并限制执行时长
        r = subprocess.run(command, shell=True, cwd=WORKDIR,
                           capture_output=True, text=True, timeout=120)
        # 合并标准输出和标准错误，防止错误信息丢失
        out = (r.stdout + r.stderr).strip()
        return out[:50000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"

def run_read(path: str, limit: int = None) -> str:
    """
    读取文件文本内容，可按行数限制返回结果长度。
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
    将文本内容写入文件，不存在的父目录会自动创建。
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
    在文件中查找旧文本，并仅替换第一处匹配。
    """
    try:
        fp = safe_path(path)
        content = fp.read_text()
        # 若目标文本不存在，则显式返回错误，避免静默失败
        if old_text not in content:
            return f"Error: Text not found in {path}"
        fp.write_text(content.replace(old_text, new_text, 1))
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"


# 工具名到具体处理函数的映射表。
# 其中 load_skill 是本文件新增的关键工具，用于按名称加载技能正文。
TOOL_HANDLERS = {
    "bash":       lambda **kw: run_bash(kw["command"]),
    "read_file":  lambda **kw: run_read(kw["path"], kw.get("limit")),
    "write_file": lambda **kw: run_write(kw["path"], kw["content"]),
    "edit_file":  lambda **kw: run_edit(kw["path"], kw["old_text"], kw["new_text"]),
    "load_skill": lambda **kw: SKILL_LOADER.get_content(kw["name"]),
}

# 提供给模型的工具定义。
# 模型看到这些 schema 后，才能在回复中主动发起对应工具调用。
TOOLS = [
    {"name": "bash", "description": "Run a shell command.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "read_file", "description": "Read file contents.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}},
    {"name": "write_file", "description": "Write content to file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    {"name": "edit_file", "description": "Replace exact text in file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]}},
    {"name": "load_skill", "description": "Load specialized knowledge by name.",
     "input_schema": {"type": "object", "properties": {"name": {"type": "string", "description": "Skill name to load"}}, "required": ["name"]}},
]


def agent_loop(messages: list):
    """
    标准的 agent 工具循环。

    工作流程：
    1. 调用模型
    2. 如果模型请求工具，则逐个执行
    3. 将工具结果作为 tool_result 回传给模型
    4. 直到模型不再发起工具调用
    """
    while True:
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages,
            tools=TOOLS, max_tokens=8000,
        )
        # 将模型响应完整写入历史，保持上下文连续
        messages.append({"role": "assistant", "content": response.content})
        # 如果本轮没有工具调用，说明模型已经完成回答
        if response.stop_reason != "tool_use":
            return
        results = []
        for block in response.content:
            if block.type == "tool_use":
                handler = TOOL_HANDLERS.get(block.name)
                try:
                    # 正常情况下按工具名分发到对应实现
                    output = handler(**block.input) if handler else f"Unknown tool: {block.name}"
                except Exception as e:
                    # 工具执行异常时，不让主循环崩溃，而是将错误返回给模型
                    output = f"Error: {e}"
                # 打印工具调用摘要，便于在终端观察流程
                print(f"> {block.name}: {str(output)[:200]}")
                # 按 Anthropic 规范构造 tool_result，与原始 tool_use_id 绑定
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": str(output)})
        # 将本轮所有工具结果作为用户消息送回模型，触发下一轮推理
        messages.append({"role": "user", "content": results})


if __name__ == "__main__":
    # history 保存完整对话历史，支持多轮连续交互
    history = []
    while True:
        try:
            # 读取用户输入，提示符中的 s05 对应当前示例编号
            query = input("\033[36ms05 >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            # 支持 Ctrl+D / Ctrl+C 优雅退出
            break
        # 输入空行、q 或 exit 时退出交互模式
        if query.strip().lower() in ("q", "exit", ""):
            break
        # 先将用户输入加入历史，再启动 agent 循环
        history.append({"role": "user", "content": query})
        agent_loop(history)
        # 从最后一条 assistant 消息里提取文本块并打印
        response_content = history[-1]["content"]
        if isinstance(response_content, list):
            for block in response_content:
                if hasattr(block, "text"):
                    print(block.text)
        # 每轮结束后输出一个空行，便于终端阅读
        print()
