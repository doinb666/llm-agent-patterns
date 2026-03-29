"""
ReAct Agent - JSON 结构化输出版本

改进点：
- Prompt 要求模型输出 JSON，字段语义明确
- 用 json.loads() 解析，三层容错 + strict=False 兜底
- 工具选择失败引导机制：错误写回 history，连续失败超限则终止
- 支持 Calculate（计算器）和 Search（搜索）两类工具
"""
import json
import re
from llm_client import HelloAgentsLLM
from tools import ToolExecutor, search, calculate

REACT_PROMPT_TEMPLATE = """
你是一个有能力调用外部工具的智能助手。

可用工具如下：
{tools}

每次回应必须是一个合法的 JSON 对象，严格遵守以下规则：
1. 所有字段值必须是单行字符串，禁止在字符串内使用换行
2. 禁止在字符串内使用 Markdown 格式（如 ** # - 等）
3. 只输出 JSON 对象本身，不要有任何其他文字

【调用工具时】输出格式：
{{
  "thought": "你的思考过程（单行）",
  "action": "工具名称",
  "action_input": "传给工具的查询内容（单行）"
}}

【已有足够信息，输出最终答案时】输出格式：
{{
  "thought": "你的思考过程（单行）",
  "action": "Finish",
  "answer_points": ["要点1", "要点2", "要点3"]
}}

注意：最终答案使用 answer_points 数组，每个元素是一条简洁的要点（单行字符串）。

现在，请开始解决以下问题：
Question: {question}
History: {history}
"""

# 连续工具失败超过此值时终止，避免死循环
MAX_CONSECUTIVE_FAILURES = 2


class ReActAgentJSON:
    def __init__(self, llm_client: HelloAgentsLLM, tool_executor: ToolExecutor,
                 max_steps: int = 5):
        self.llm_client = llm_client
        self.tool_executor = tool_executor
        self.max_steps = max_steps
        self.history = []

    def run(self, question: str):
        self.history = []
        current_step = 0

        while current_step < self.max_steps:
            current_step += 1
            print(f"\n--- 第 {current_step} 步 ---")

            tools_desc = self.tool_executor.getAvailableTools()
            history_str = "\n".join(self.history)
            prompt = REACT_PROMPT_TEMPLATE.format(
                tools=tools_desc, question=question, history=history_str
            )

            messages = [{"role": "user", "content": prompt}]
            response_text = self.llm_client.think(messages=messages)
            if not response_text:
                print("错误：LLM未能返回有效响应。"); break

            parsed = self._parse_output(response_text)
            if parsed is None:
                print("警告：未能解析出有效的JSON响应，流程终止。"); break

            thought = parsed.get("thought", "")
            action = parsed.get("action", "").strip()
            action_input = parsed.get("action_input", "").strip()

            if thought:
                print(f"🤔 思考: {thought}")
            if not action:
                print("警告：JSON 中缺少 action 字段，流程终止。"); break

            if action == "Finish":
                answer_points = parsed.get("answer_points")
                if answer_points and isinstance(answer_points, list):
                    final_answer = "\n".join(f"- {p}" for p in answer_points)
                else:
                    final_answer = parsed.get("action_input", "").strip()
                print(f"🎉 最终答案:\n{final_answer}")
                return final_answer

            # ── 工具调用与失败引导 ────────────────────────────────────────────
            print(f"🎬 行动: {action}[{action_input}]")
            tool_function = self.tool_executor.getTool(action)

            if tool_function is None:
                # 工具名不存在：记录失败，写入引导信息
                fail_count = self.tool_executor.recordFailure(action)
                error_reason = f"工具名 '{action}' 不存在"
                guidance = self.tool_executor.buildFailureGuidance(action, error_reason)
                print(f"⚠️  {guidance}")
                self.history.append(f"Action: {action}[{action_input}]")
                self.history.append(f"Observation: {guidance}")
                if fail_count >= MAX_CONSECUTIVE_FAILURES:
                    print(f"❌ 工具调用连续失败 {fail_count} 次，终止流程。")
                    break
                continue

            if not action_input:
                # 参数为空：记录失败，写入引导信息
                fail_count = self.tool_executor.recordFailure(action)
                error_reason = "action_input 参数为空，请提供有效的输入内容"
                guidance = self.tool_executor.buildFailureGuidance(action, error_reason)
                print(f"⚠️  {guidance}")
                self.history.append(f"Action: {action}[]")
                self.history.append(f"Observation: {guidance}")
                if fail_count >= MAX_CONSECUTIVE_FAILURES:
                    print(f"❌ 工具调用连续失败 {fail_count} 次，终止流程。")
                    break
                continue

            # 工具调用成功，重置失败计数
            self.tool_executor.resetFailures(action)
            observation = tool_function(action_input)

            print(f"👀 观察: {observation}")
            observation_trimmed = observation[:2000] if len(observation) > 2000 else observation
            self.history.append(f"Action: {action}[{action_input}]")
            self.history.append(f"Observation: {observation_trimmed}")

        print("已达到最大步数，流程终止。")
        return None

    def _parse_output(self, text: str) -> dict | None:
        """
        从 LLM 输出中提取 JSON。三层容错，每层均尝试 strict=False 兜底。
        """
        def try_loads(s: str) -> dict | None:
            s = s.strip()
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                pass
            try:
                return json.loads(s, strict=False)
            except json.JSONDecodeError:
                pass
            return None

        # 策略1：直接解析整段文本
        result = try_loads(text)
        if result is not None:
            return result

        # 策略2：从 markdown ```json ... ``` 代码块中提取
        code_block = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if code_block:
            result = try_loads(code_block.group(1))
            if result is not None:
                return result

        # 策略3：找第一个完整的 { ... } 块
        brace_match = re.search(r"\{[\s\S]*\}", text)
        if brace_match:
            result = try_loads(brace_match.group(0))
            if result is not None:
                return result

        print(f"❌ 无法从以下内容中解析 JSON:\n{text[:300]}...")
        return None


if __name__ == '__main__':
    llm = HelloAgentsLLM()
    tool_executor = ToolExecutor()

    tool_executor.registerTool(
        "Search",
        "网页搜索引擎。用于查询时事、事实等知识库中没有的信息。",
        search,
        category="search",
    )
    tool_executor.registerTool(
        "Calculate",
        "数学计算器。用于精确计算数学表达式，支持 + - * / // % ** 和括号，也支持中文符号 × ÷。",
        calculate,
        category="math",
    )

    agent = ReActAgentJSON(llm_client=llm, tool_executor=tool_executor)

    print("\n========== 测试1：数学计算 ==========")
    agent.run("计算 (123 + 456) × 789 ÷ 12 的结果是多少？")

    print("\n========== 测试2：信息查询 ==========")
    agent.run("华为最新的手机是哪一款？它的主要卖点是什么？")
