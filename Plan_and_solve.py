import os
import ast
from llm_client import HelloAgentsLLM
from dotenv import load_dotenv
from typing import List, Dict

try:
    load_dotenv()
except FileNotFoundError:
    print("警告：未找到 .env 文件，将使用系统环境变量。")
except Exception as e:
    print(f"警告：加载 .env 文件时出错: {e}")

# ── 1. 规划器 ────────────────────────────────────────────────────────────────

PLANNER_PROMPT_TEMPLATE = """
你是一个顶级的AI规划专家。你的任务是将用户提出的复杂问题分解成一个由多个简单步骤组成的行动计划。
请确保计划中的每个步骤都是一个独立的、可执行的子任务，并且严格按照逻辑顺序排列。
你的输出必须是一个Python列表，其中每个元素都是一个描述子任务的字符串。

问题: {question}

请严格按照以下格式输出你的计划，```python与```作为前后缀是必要的:
```python
["步骤1", "步骤2", "步骤3", ...]
```
"""

# 动态重规划专用 Prompt：已知哪些步骤成功了、哪里失败了，重新规划剩余部分
REPLAN_PROMPT_TEMPLATE = """
你是一个顶级的AI规划专家。在执行一个任务计划时，某个步骤失败了，需要你重新规划剩余的步骤。

# 原始问题:
{question}

# 已成功完成的历史步骤:
{history}

# 失败的步骤及原因:
步骤: {failed_step}
失败原因: {failure_reason}

请根据以上信息，重新生成从当前位置开始的、能够完成原始问题的剩余步骤计划。
只输出剩余步骤，不要重复已完成的步骤。

请严格按照以下格式输出:
```python
["新步骤1", "新步骤2", ...]
```
"""

# 执行结果评估 Prompt：判断步骤结果是否合理
EVALUATOR_PROMPT_TEMPLATE = """
你是一个AI质量评估专家。请判断以下步骤的执行结果是否合理。

# 原始问题: {question}
# 当前步骤: {step}
# 执行结果: {result}

评估标准：
- 只要执行结果与步骤目标相关且有实质内容，即为通过
- 信息收集、需求确认、方案列举、模板生成等步骤，有实质输出即为通过
- 仅当结果与步骤完全无关，或明显是错误/异常时，才判为不通过

只输出 JSON，不要有任何其他文字：{{"ok": true}} 或 {{"ok": false, "reason": "失败原因"}}
"""


class Planner:
    def __init__(self, llm_client: HelloAgentsLLM):
        self.llm_client = llm_client

    def plan(self, question: str) -> list[str]:
        prompt = PLANNER_PROMPT_TEMPLATE.format(question=question)
        messages = [{"role": "user", "content": prompt}]
        print("--- 正在生成计划 ---")
        response_text = self.llm_client.think(messages=messages) or ""
        return self._parse_plan(response_text)

    def replan(self, question: str, history: str,
               failed_step: str, failure_reason: str) -> list[str]:
        """动态重规划：基于失败信息重新生成剩余步骤。"""
        prompt = REPLAN_PROMPT_TEMPLATE.format(
            question=question, history=history,
            failed_step=failed_step, failure_reason=failure_reason
        )
        messages = [{"role": "user", "content": prompt}]
        print("🔄 正在动态重规划剩余步骤...")
        response_text = self.llm_client.think(messages=messages) or ""
        return self._parse_plan(response_text)

    def _parse_plan(self, response_text: str) -> list[str]:
        try:
            plan_str = response_text.split("```python")[1].split("```")[0].strip()
            plan = ast.literal_eval(plan_str)
            if isinstance(plan, list):
                print(f"✅ 计划已生成，共 {len(plan)} 步")
                return plan
            return []
        except (ValueError, SyntaxError, IndexError) as e:
            print(f"❌ 解析计划时出错: {e}")
            return []


# ── 2. 执行器（支持动态重规划）────────────────────────────────────────────────

EXECUTOR_PROMPT_TEMPLATE = """
你是一位顶级的AI执行专家。你的任务是严格按照给定的计划，一步步地解决问题。
你将收到原始问题、完整的计划、以及到目前为止已经完成的步骤和结果。
请你专注于解决"当前步骤"，并仅输出该步骤的最终答案，不要输出任何额外的解释或对话。

# 原始问题:
{question}

# 完整计划:
{plan}

# 历史步骤与结果:
{history}

# 当前步骤:
{current_step}

请仅输出针对"当前步骤"的回答:
"""


class Executor:
    def __init__(self, llm_client: HelloAgentsLLM, max_replan: int = 2):
        self.llm_client = llm_client
        self.max_replan = max_replan  # 最多允许重规划次数

    def execute(self, question: str, plan: list[str],
                planner: Planner) -> str:
        """
        执行计划，支持动态重规划。
        每步执行后评估结果，失败则触发 replan，替换剩余步骤继续执行。
        """
        history = ""
        final_answer = ""
        replan_count = 0
        i = 0

        print("\n--- 正在执行计划 ---")
        while i < len(plan):
            step = plan[i]
            step_num = i + 1
            print(f"\n-> 正在执行步骤 {step_num}/{len(plan)}: {step}")

            prompt = EXECUTOR_PROMPT_TEMPLATE.format(
                question=question,
                plan="\n".join(f"{j+1}. {s}" for j, s in enumerate(plan)),
                history=history if history else "无",
                current_step=step,
            )
            result = self.llm_client.think(
                messages=[{"role": "user", "content": prompt}]
            ) or ""

            # 评估结果是否合理
            ok, reason = self._evaluate(question, step, result)

            if ok:
                history += f"步骤 {step_num}: {step}\n结果: {result}\n\n"
                final_answer = result
                print(f"✅ 步骤 {step_num} 完成")
                i += 1
            else:
                print(f"⚠️  步骤 {step_num} 结果不符合预期: {reason}")
                if replan_count >= self.max_replan:
                    print(f"❌ 已达到最大重规划次数 ({self.max_replan})，终止执行。")
                    break

                # 触发动态重规划，替换剩余步骤
                new_remaining = planner.replan(
                    question=question,
                    history=history if history else "无",
                    failed_step=step,
                    failure_reason=reason,
                )
                if not new_remaining:
                    print("❌ 重规划失败，无法继续。")
                    break

                print(f"✅ 重规划成功，新增 {len(new_remaining)} 个步骤替换原剩余计划")
                # 用新计划替换当前及之后的所有步骤
                plan = plan[:i] + new_remaining
                replan_count += 1
                # 不推进 i，用新步骤重新执行当前位置

        return final_answer

    def _evaluate(self, question: str, step: str, result: str) -> tuple[bool, str]:
        """
        调用 LLM 评估步骤结果。
        返回 (是否通过, 失败原因)。
        结果为空视为失败；JSON 解析失败则默认通过（避免评估本身阻断流程）。
        注意：信息收集、需求确认类步骤只要有实质输出即视为通过。
        """
        if not result.strip():
            return False, "步骤执行结果为空"

        import json, re
        prompt = EVALUATOR_PROMPT_TEMPLATE.format(
            question=question, step=step, result=result
        )
        eval_text = self.llm_client.think(
            messages=[{"role": "user", "content": prompt}]
        ) or ""

        # 从响应中提取 JSON，优先匹配 ```json 代码块，再匹配裸 {}
        code_block = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", eval_text, re.DOTALL)
        raw_block = re.search(r"\{.*?\}", eval_text, re.DOTALL)
        match = code_block or raw_block
        if match:
            json_str = code_block.group(1) if code_block else raw_block.group(0)
            try:
                data = json.loads(json_str)
                if data.get("ok") is False:
                    return False, data.get("reason", "未知原因")
                return True, ""
            except json.JSONDecodeError:
                pass
        # 解析失败默认通过，避免评估阻断正常流程
        return True, ""


# ── 3. 分层规划 Agent ─────────────────────────────────────────────────────────

HIGHLEVEL_PLAN_PROMPT = """
你是一个顶级战略规划专家。请将以下复杂任务分解为 3-5 个高层次的抽象阶段。
每个阶段代表一个大方向，不需要具体细节。

任务: {question}

```python
["高层阶段1", "高层阶段2", ...]
```
"""

SUBPLAN_PROMPT = """
你是一个执行规划专家。请将以下高层阶段细化为 2-4 个具体可执行的子步骤。

原始任务: {question}
当前高层阶段: {high_level_step}
已完成的高层阶段: {completed_stages}

```python
["子步骤1", "子步骤2", ...]
```
"""


class HierarchicalPlanAgent:
    """
    分层规划智能体：
    第一层：生成高层抽象计划（3-5个阶段）
    第二层：针对每个阶段动态生成具体子步骤
    优势：高层计划稳定，子步骤可按需生成，失败时只重规划当前阶段
    """

    def __init__(self, llm_client: HelloAgentsLLM):
        self.llm_client = llm_client
        self.planner = Planner(llm_client)
        # 分层规划中子步骤失败直接跳过，不再触发重规划（避免步骤无限膨胀）
        self.executor = Executor(llm_client, max_replan=0)

    def _generate_subplan(self, question: str, high_level_step: str,
                          completed_stages: str) -> list[str]:
        prompt = SUBPLAN_PROMPT.format(
            question=question,
            high_level_step=high_level_step,
            completed_stages=completed_stages if completed_stages else "无",
        )
        response = self.llm_client.think(
            messages=[{"role": "user", "content": prompt}]
        ) or ""
        return self.planner._parse_plan(response)

    def run(self, question: str):
        print(f"\n{'='*50}")
        print(f"【分层规划】任务: {question}")
        print('='*50)

        # 第一层：生成高层计划
        hl_prompt = HIGHLEVEL_PLAN_PROMPT.format(question=question)
        hl_response = self.llm_client.think(
            messages=[{"role": "user", "content": hl_prompt}]
        ) or ""
        high_level_plan = self.planner._parse_plan(hl_response)

        if not high_level_plan:
            print("❌ 高层计划生成失败")
            return

        print(f"\n📋 高层计划 ({len(high_level_plan)} 个阶段):")
        for i, stage in enumerate(high_level_plan, 1):
            print(f"  {i}. {stage}")

        # 第二层：逐阶段展开子步骤并执行
        all_results = []
        completed_stages = ""

        for stage_idx, stage in enumerate(high_level_plan, 1):
            print(f"\n{'─'*40}")
            print(f"▶ 阶段 {stage_idx}/{len(high_level_plan)}: {stage}")

            subplan = self._generate_subplan(question, stage, completed_stages)
            if not subplan:
                print(f"⚠️  阶段 {stage_idx} 子计划生成失败，跳过")
                continue

            print(f"  子步骤: {subplan}")
            result = self.executor.execute(question, subplan, self.planner)
            all_results.append(f"[{stage}]: {result}")
            completed_stages += f"{stage_idx}. {stage}\n"

        print(f"\n{'='*50}")
        print("【分层规划完成】各阶段结果摘要:")
        for r in all_results:
            print(f"  {r[:100]}...")


# ── 4. 原版 PlanAndSolveAgent（保持不变）────────────────────────────────────

class PlanAndSolveAgent:
    def __init__(self, llm_client: HelloAgentsLLM):
        self.llm_client = llm_client
        self.planner = Planner(self.llm_client)
        self.executor = Executor(self.llm_client)

    def run(self, question: str):
        print(f"\n--- 开始处理问题 ---\n问题: {question}")
        plan = self.planner.plan(question)
        if not plan:
            print("\n--- 任务终止 --- \n无法生成有效的行动计划。")
            return
        final_answer = self.executor.execute(question, plan, self.planner)
        print(f"\n--- 任务完成 ---\n最终答案: {final_answer}")


# ── 5. 主函数 ────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    try:
        llm_client = HelloAgentsLLM()

        print("\n========== 测试1：原版静态规划 ==========")
        agent = PlanAndSolveAgent(llm_client)
        agent.run("一个水果店周一卖出了15个苹果。周二卖出的苹果数量是周一的两倍。"
                  "周三卖出的数量比周二少了5个。请问这三天总共卖出了多少个苹果？")

        print("\n========== 测试2：分层规划（商务旅行场景）==========")
        hier_agent = HierarchicalPlanAgent(llm_client)
        hier_agent.run("预订一次从北京到上海的商务旅行，包括机票、酒店和租车。")

    except ValueError as e:
        print(e)

