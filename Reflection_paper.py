"""
学术论文写作助手 - 多维度 Reflection 机制
终止条件改进：
  1. 量化评分（每个维度 0-10 分）
  2. 多维度全面评审（逻辑性、创新性、语言表达、引用规范）
  3. 收敛检测（连续两轮总分提升 < 阈值则视为收敛）
  4. 质量达标（所有维度均 >= 合格线则提前终止）
  5. 保底最大迭代次数防止死循环
"""

import re
import json
from typing import List, Dict, Any, Optional
from llm_client import HelloAgentsLLM


# ============================================================
# 模块 1: 记忆模块（复用并扩展原有设计）
# ============================================================

class PaperMemory:
    """存储论文各版本与每轮多维度评审记录。"""

    def __init__(self):
        self.drafts: List[str] = []           # 每轮论文草稿
        self.review_history: List[Dict] = []  # 每轮评审结果（含各维度分数）

    def add_draft(self, draft: str):
        self.drafts.append(draft)
        print(f"📄 草稿已保存（第 {len(self.drafts)} 版）")

    def add_review(self, review: Dict):
        self.review_history.append(review)

    def get_latest_draft(self) -> Optional[str]:
        return self.drafts[-1] if self.drafts else None

    def get_latest_score(self) -> Optional[float]:
        if self.review_history:
            return self.review_history[-1].get("total_score")
        return None

    def get_previous_score(self) -> Optional[float]:
        if len(self.review_history) >= 2:
            return self.review_history[-2].get("total_score")
        return None

    def get_review_trajectory(self) -> str:
        """将历史评审格式化为提示词上下文。"""
        if not self.review_history:
            return "无"
        lines = []
        for i, r in enumerate(self.review_history, 1):
            lines.append(
                f"第{i}轮评审 | 总分: {r.get('total_score', '?'):.1f}/10\n"
                f"  逻辑性: {r['scores'].get('logic', '?')}/10  "
                f"创新性: {r['scores'].get('innovation', '?')}/10  "
                f"语言表达: {r['scores'].get('language', '?')}/10  "
                f"引用规范: {r['scores'].get('citation', '?')}/10\n"
                f"  主要问题: {r.get('summary', '')}"
            )
        return "\n".join(lines)


# ============================================================
# 模块 2: 提示词模板
# ============================================================

DRAFT_PROMPT = """
你是一位顶尖学术期刊的资深作者，擅长撰写严谨的学术论文。
请根据以下主题，撰写一篇学术论文草稿（包含摘要、引言、方法、实验/分析、结论）。
要求：有清晰的论证逻辑，引用格式使用 [作者, 年份] 形式，语言学术规范。

主题: {topic}

请直接输出论文正文，不要添加额外说明。
"""

MULTI_DIM_REVIEW_PROMPT = """
你是一位顶级学术期刊的评审专家，请从以下四个维度对论文草稿进行严格评审，
并为每个维度打分（0-10 分，10 分为满分）：

维度定义：
- logic（段落逻辑性）: 论证是否严密，段落之间是否有清晰的逻辑递进
- innovation（方法创新性）: 研究方法或观点是否有新意，相比已有工作的贡献是否清晰
- language（语言表达）: 学术语言是否规范、表达是否准确简洁
- citation（引用规范）: 引用格式是否统一，引用是否支撑了论点

论文草稿：
{draft}

历史评审记录（供参考，避免重复指出已改进的问题）：
{history}

你必须严格按照以下 JSON 格式输出，不要输出任何其他内容：
{{
  "scores": {{
    "logic": <0-10的整数>,
    "innovation": <0-10的整数>,
    "language": <0-10的整数>,
    "citation": <0-10的整数>
  }},
  "feedback": {{
    "logic": "<针对逻辑性的具体改进建议>",
    "innovation": "<针对创新性的具体改进建议>",
    "language": "<针对语言表达的具体改进建议>",
    "citation": "<针对引用规范的具体改进建议>"
  }},
  "summary": "<本轮最需要优先改进的1-2个核心问题>"
}}
"""

REFINE_PROMPT = """
你是一位顶尖学术作者，请根据评审专家的详细反馈，对论文草稿进行针对性修改。

原始主题: {topic}

当前草稿:
{draft}

评审反馈（请重点解决以下问题）:
- 段落逻辑性 ({logic_score}/10): {logic_feedback}
- 方法创新性 ({innovation_score}/10): {innovation_feedback}
- 语言表达 ({language_score}/10): {language_feedback}
- 引用规范 ({citation_score}/10): {citation_feedback}

优先改进: {summary}

请输出改进后的完整论文正文，不要添加额外说明。
"""


# ============================================================
# 模块 3: 终止条件判断器（核心改进）
# ============================================================

class SmartStopChecker:
    """
    多维度智能终止条件判断器。

    终止条件（满足任意一个即停止）：
      1. 质量达标：所有维度分数 >= qualify_threshold
      2. 收敛：连续两轮总分提升 < convergence_delta
      3. 达到最大迭代次数（保底）
    """

    def __init__(
        self,
        qualify_threshold: float = 8.0,  # 各维度达标线
        convergence_delta: float = 0.5,  # 收敛判断阈值（分数提升小于此值视为收敛）
    ):
        self.qualify_threshold = qualify_threshold
        self.convergence_delta = convergence_delta

    def check(self, memory: PaperMemory) -> tuple[bool, str]:
        """
        返回 (should_stop, reason)
        """
        if not memory.review_history:
            return False, ""

        latest = memory.review_history[-1]
        scores = latest["scores"]
        total = latest["total_score"]

        # 条件 1：所有维度均达标
        all_qualified = all(s >= self.qualify_threshold for s in scores.values())
        if all_qualified:
            return True, (
                f"所有维度均达到 {self.qualify_threshold} 分以上，论文质量达标！\n"
                f"各维度分数: {scores}"
            )

        # 条件 2：收敛检测（至少有两轮评审才能比较）
        prev_score = memory.get_previous_score()
        if prev_score is not None:
            improvement = total - prev_score
            if improvement < self.convergence_delta:
                # 找出未达标维度给出提示
                weak_dims = [dim for dim, s in scores.items() if s < self.qualify_threshold]
                return True, (
                    f"连续两轮总分提升仅 {improvement:.2f} 分（阈值 {self.convergence_delta}），已收敛。\n"
                    f"当前总分: {total:.1f}/10，未达标维度: {weak_dims}（可人工继续优化）"
                )

        return False, ""


# ============================================================
# 模块 4: 论文写作 Reflection Agent
# ============================================================

class PaperReflectionAgent:
    """
    学术论文写作助手，采用多维度 Reflection 机制。
    """

    def __init__(self, llm_client, max_iterations: int = 5):
        self.llm_client = llm_client
        self.memory = PaperMemory()
        self.stop_checker = SmartStopChecker(
            qualify_threshold=8.0,
            convergence_delta=0.5,
        )
        self.max_iterations = max_iterations

    def run(self, topic: str) -> str:
        print(f"\n{'='*60}")
        print(f"学术论文写作助手启动")
        print(f"主题: {topic}")
        print(f"最大迭代轮次: {self.max_iterations}")
        print(f"{'='*60}")

        # Step 1: 生成初稿
        print("\n[Step 1] 生成初始草稿...")
        draft = self._call_llm(DRAFT_PROMPT.format(topic=topic))
        self.memory.add_draft(draft)

        # Step 2: 迭代 Reflection
        for iteration in range(1, self.max_iterations + 1):
            print(f"\n{'─'*50}")
            print(f"[第 {iteration}/{self.max_iterations} 轮 Reflection]")

            # a. 多维度评审
            print("  → 多维度评审中...")
            current_draft = self.memory.get_latest_draft()
            review = self._multi_dim_review(current_draft)

            if review is None:
                print("  ❌ 评审解析失败，跳过本轮")
                continue

            self.memory.add_review(review)
            self._print_review_summary(review, iteration)

            # b. 智能终止判断
            should_stop, reason = self.stop_checker.check(self.memory)
            if should_stop:
                print(f"\n✅ 智能终止触发: {reason}")
                break

            # c. 定向优化
            print("  → 根据反馈优化论文...")
            refined = self._refine(topic, current_draft, review)
            self.memory.add_draft(refined)

        else:
            print(f"\n⚠️  已达最大迭代次数 {self.max_iterations} 轮，任务结束。")

        final = self.memory.get_latest_draft()
        print(f"\n{'='*60}")
        print("最终论文已生成（完整内容如下）：")
        print(f"{'='*60}\n")
        print(final)
        return final

    # ── 内部方法 ──────────────────────────────────────────────

    def _call_llm(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        return self.llm_client.think(messages=messages) or ""

    def _multi_dim_review(self, draft: str) -> Optional[Dict]:
        """调用 LLM 进行多维度评审，返回解析后的字典。"""
        prompt = MULTI_DIM_REVIEW_PROMPT.format(
            draft=draft,
            history=self.memory.get_review_trajectory() or "无",
        )
        raw = self._call_llm(prompt)

        # 提取 JSON（兼容 LLM 在 JSON 前后输出多余文字的情况）
        try:
            # 尝试直接解析
            data = json.loads(raw)
        except json.JSONDecodeError:
            # 提取第一个 { ... } 块
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not match:
                print("  ❌ 无法从评审响应中提取 JSON")
                return None
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError as e:
                print(f"  ❌ JSON 解析失败: {e}")
                return None

        scores = data.get("scores", {})
        # 计算加权总分（四个维度权重可调整）
        weights = {"logic": 0.3, "innovation": 0.3, "language": 0.2, "citation": 0.2}
        total = sum(scores.get(dim, 0) * w for dim, w in weights.items())
        data["total_score"] = round(total, 2)
        return data

    def _refine(self, topic: str, draft: str, review: Dict) -> str:
        scores = review.get("scores", {})
        feedback = review.get("feedback", {})
        prompt = REFINE_PROMPT.format(
            topic=topic,
            draft=draft,
            logic_score=scores.get("logic", "?"),
            innovation_score=scores.get("innovation", "?"),
            language_score=scores.get("language", "?"),
            citation_score=scores.get("citation", "?"),
            logic_feedback=feedback.get("logic", "无"),
            innovation_feedback=feedback.get("innovation", "无"),
            language_feedback=feedback.get("language", "无"),
            citation_feedback=feedback.get("citation", "无"),
            summary=review.get("summary", ""),
        )
        return self._call_llm(prompt)

    def _print_review_summary(self, review: Dict, iteration: int):
        scores = review.get("scores", {})
        total = review.get("total_score", 0)
        print(f"\n  📊 第 {iteration} 轮评审结果:")
        print(f"     总分(加权): {total:.1f}/10")
        print(f"     逻辑性:   {scores.get('logic', '?')}/10")
        print(f"     创新性:   {scores.get('innovation', '?')}/10")
        print(f"     语言表达: {scores.get('language', '?')}/10")
        print(f"     引用规范: {scores.get('citation', '?')}/10")
        print(f"     核心问题: {review.get('summary', '')}")


# ============================================================
# 主函数入口
# ============================================================

if __name__ == "__main__":
    try:
        llm_client = HelloAgentsLLM()
    except Exception as e:
        print(f"初始化 LLM 客户端失败: {e}")
        exit()

    agent = PaperReflectionAgent(llm_client, max_iterations=5)

    topic = "基于大语言模型的自动代码生成：挑战、方法与未来展望"
    agent.run(topic)
