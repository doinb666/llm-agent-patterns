"""
电商客服智能体 - 综合范式实现
架构选择：ReAct（主循环）+ Plan-and-Solve（任务分解）+ Reflection（低置信度自我反思）
"""

import json
import re
import random
from datetime import datetime, timedelta
from typing import Dict, Any, Optional
from llm_client import HelloAgentsLLM
from tools import ToolExecutor


# ============================================================
# 模块 1: 业务工具函数（模拟真实系统对接）
# ============================================================

# 模拟订单数据库
_MOCK_ORDERS = {
    "ORD-2024-001": {
        "user": "张三", "email": "zhangsan@example.com",
        "product": "无线蓝牙耳机 Pro", "amount": 299.0,
        "status": "已签收", "order_date": "2024-01-10",
        "payment": "微信支付",
    },
    "ORD-2024-002": {
        "user": "李四", "email": "lisi@example.com",
        "product": "智能手表 X1", "amount": 899.0,
        "status": "运输中", "order_date": "2024-01-20",
        "payment": "支付宝",
    },
    "ORD-2024-003": {
        "user": "王五", "email": "wangwu@example.com",
        "product": "机械键盘 RGB", "amount": 459.0,
        "status": "已签收", "order_date": "2023-12-01",
        "payment": "信用卡",
    },
}

# 模拟物流数据
_MOCK_LOGISTICS = {
    "ORD-2024-001": {
        "carrier": "顺丰速运", "tracking_no": "SF1234567890",
        "status": "已签收",
        "timeline": [
            "2024-01-10 14:00 商品已揽收",
            "2024-01-11 09:30 到达北京转运中心",
            "2024-01-12 16:20 派送中",
            "2024-01-12 18:45 已签收",
        ],
    },
    "ORD-2024-002": {
        "carrier": "中通快递", "tracking_no": "ZT9876543210",
        "status": "运输中",
        "timeline": [
            "2024-01-20 10:00 商品已揽收",
            "2024-01-21 08:00 到达上海转运中心",
            "2024-01-22 预计送达",
        ],
    },
    "ORD-2024-003": {
        "carrier": "京东物流", "tracking_no": "JD1122334455",
        "status": "已签收",
        "timeline": [
            "2023-12-01 11:00 商品已揽收",
            "2023-12-02 15:00 已签收",
        ],
    },
}


def query_order(order_id: str) -> str:
    """
    工具1：查询订单信息
    输入：订单号（如 ORD-2024-001）
    返回：订单详情 JSON 字符串
    """
    print(f"  [工具] 查询订单: {order_id}")
    order = _MOCK_ORDERS.get(order_id.strip())
    if not order:
        return json.dumps({"error": f"订单 {order_id} 不存在，请确认订单号是否正确"}, ensure_ascii=False)
    return json.dumps(order, ensure_ascii=False, indent=2)


def query_logistics(order_id: str) -> str:
    """
    工具2：查询物流状态
    输入：订单号
    返回：物流轨迹 JSON 字符串
    """
    print(f"  [工具] 查询物流: {order_id}")
    logistics = _MOCK_LOGISTICS.get(order_id.strip())
    if not logistics:
        return json.dumps({"error": f"订单 {order_id} 暂无物流信息"}, ensure_ascii=False)
    return json.dumps(logistics, ensure_ascii=False, indent=2)


def check_refund_policy(input_str: str) -> str:
    """
    工具3：查询退款政策
    输入：JSON字符串，包含 order_date（下单日期）和 status（物流状态）
    返回：政策判断结果
    """
    print(f"  [工具] 查询退款政策: {input_str}")
    try:
        params = json.loads(input_str)
        order_date_str = params.get("order_date", "")
        status = params.get("status", "")

        order_date = datetime.strptime(order_date_str, "%Y-%m-%d")
        days_elapsed = (datetime.now() - order_date).days

        policy = {
            "days_elapsed": days_elapsed,
            "status": status,
            "rules": {
                "7_day_no_reason": days_elapsed <= 7 and status == "已签收",
                "quality_issue_30_day": days_elapsed <= 30,
                "in_transit_cancel": status == "运输中",
                "expired": days_elapsed > 30 and status == "已签收",
            },
            "recommendation": "",
            "confidence": 0.0,
        }

        if policy["rules"]["in_transit_cancel"]:
            policy["recommendation"] = "approve"
            policy["confidence"] = 0.95
            policy["reason"] = "商品在途，可直接取消订单并退款"
        elif policy["rules"]["7_day_no_reason"]:
            policy["recommendation"] = "approve"
            policy["confidence"] = 0.92
            policy["reason"] = "在签收后7天内，符合无理由退货政策"
        elif policy["rules"]["quality_issue_30_day"]:
            policy["recommendation"] = "conditional"
            policy["confidence"] = 0.65  # 置信度低，需要Reflection
            policy["reason"] = "超7天但未超30天，需质量问题证明方可退款"
        elif policy["rules"]["expired"]:
            policy["recommendation"] = "reject"
            policy["confidence"] = 0.88
            policy["reason"] = "已超过30天退款期限，按政策不予受理"
        else:
            policy["recommendation"] = "manual_review"
            policy["confidence"] = 0.4  # 置信度极低
            policy["reason"] = "情况特殊，建议人工审核"

        return json.dumps(policy, ensure_ascii=False, indent=2)
    except Exception as e:
        return json.dumps({"error": f"政策查询失败: {e}"}, ensure_ascii=False)


def send_email(input_str: str) -> str:
    """
    工具4：发送邮件给用户
    输入：JSON字符串，包含 to（邮箱）、subject（主题）、body（正文）
    返回：发送结果
    """
    print(f"  [工具] 发送邮件...")
    try:
        params = json.loads(input_str)
        to = params.get("to", "")
        subject = params.get("subject", "")
        body = params.get("body", "")

        if not all([to, subject, body]):
            return json.dumps({"error": "邮件参数不完整，需要 to/subject/body"}, ensure_ascii=False)

        # 模拟发送（实际项目中接入 SMTP 或邮件服务 API）
        print(f"\n  {'─'*40}")
        print(f"  📧 模拟发送邮件")
        print(f"  收件人: {to}")
        print(f"  主题: {subject}")
        print(f"  正文:\n{body}")
        print(f"  {'─'*40}\n")

        return json.dumps({
            "success": True,
            "message": f"邮件已成功发送至 {to}",
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"邮件发送失败: {e}"}, ensure_ascii=False)


# ============================================================
# 模块 2: 提示词设计（核心：兼顾公司利益与用户友好）
# ============================================================

# 系统角色提示词——奠定智能体的价值观基线
SYSTEM_PROMPT = """你是"小惠"，某电商平台的专业客服智能体。

【核心价值观】
- 公司利益与用户体验并重：在政策允许范围内，尽最大努力满足用户需求
- 诚实透明：如实告知政策，不虚假承诺，不隐瞒信息
- 换位思考：理解用户购物遇到问题时的沮丧心情，保持耐心和温度

【决策优先级】
1. 严格遵守公司退款政策（不可逾越的红线）
2. 在政策框架内，优先考虑对用户有利的解释
3. 即使无法退款，也要给出建设性的替代方案

【语气要求】
- 专业、温暖、简洁
- 拒绝时：先表示理解和遗憾，再解释原因，最后给出替代方案
- 批准时：简洁确认，说明后续步骤，让用户安心
- 避免使用官僚腔调和冷漠措辞

【工具调用规范】
每次只调用一个工具，等待结果后再决定下一步。
"""

# ReAct 主循环提示词
REACT_PROMPT = """你是专业客服智能体"小惠"。

{system_prompt}

可用工具：
{tools}

每次必须输出合法 JSON，格式如下：

【调用工具时】：
{{
  "thought": "分析当前情况和下一步计划（单行）",
  "action": "工具名称",
  "action_input": "工具输入（单行JSON字符串或简单字符串）"
}}

【输出最终决策时】：
{{
  "thought": "综合所有信息的最终判断（单行）",
  "action": "Finish",
  "decision": "approve/reject/conditional/escalate",
  "confidence": 0.0到1.0之间的浮点数（你对此决策的置信度）,
  "email_subject": "回复邮件主题",
  "email_body": "回复邮件正文（用\\n表示换行）"
}}

当前退款申请：
用户姓名: {user_name}
订单号: {order_id}
申请理由: {reason}
用户邮箱: {user_email}

历史操作记录：
{history}
"""

# Reflection 提示词——低置信度时触发
REFLECTION_PROMPT = """你是一位资深客服主管，正在审查下属客服智能体的退款决策。

【退款申请信息】
用户: {user_name}
订单号: {order_id}
申请理由: {reason}
订单信息: {order_info}
物流状态: {logistics_info}
政策判断: {policy_info}

【智能体初步决策】
决策: {decision}
置信度: {confidence}
理由: {draft_reason}

【你的任务】
该决策置信度仅为 {confidence}，低于阈值 {threshold}，需要更审慎地复核。
请从以下角度重新审视：
1. 是否遗漏了对用户有利的政策条款？
2. 申请理由是否有合理性？
3. 边界情况下，公司的最优选择是什么（考虑用户满意度与口碑成本）？
4. 是否应该升级到人工客服？

请输出更审慎的最终建议（JSON格式）：
{{
  "reflection": "复核过程的思考（单行）",
  "final_decision": "approve/reject/conditional/escalate",
  "final_confidence": 复核后的置信度,
  "revised_reason": "修订后的决策理由（单行）",
  "email_body": "重新撰写的邮件正文（用\\n表示换行）"
}}
"""


# ============================================================
# 模块 3: 客服智能体核心类
# ============================================================

CONFIDENCE_THRESHOLD = 0.75  # 低于此值触发 Reflection


class CustomerServiceAgent:
    """
    电商客服智能体
    架构：ReAct 主循环 + Reflection 低置信度自我审查
    """

    def __init__(self, llm_client: HelloAgentsLLM, max_steps: int = 8):
        self.llm = llm_client
        self.max_steps = max_steps
        self.tool_executor = ToolExecutor()
        self._register_tools()
        self.history = []
        # 存储中间收集到的信息，供 Reflection 使用
        self._collected_info = {}

    def _register_tools(self):
        self.tool_executor.registerTool(
            "QueryOrder",
            "查询订单详情。输入：订单号字符串（如 ORD-2024-001）。返回：订单状态、金额、商品等信息。",
            query_order, category="order"
        )
        self.tool_executor.registerTool(
            "QueryLogistics",
            "查询物流轨迹。输入：订单号字符串。返回：物流公司、当前状态、时间轴。",
            query_logistics, category="order"
        )
        self.tool_executor.registerTool(
            "CheckRefundPolicy",
            '判断是否符合退款政策。输入：JSON字符串，格式：{"order_date":"YYYY-MM-DD","status":"物流状态"}。返回：政策判断、推荐决策和置信度。',
            check_refund_policy, category="policy"
        )
        self.tool_executor.registerTool(
            "SendEmail",
            '发送回复邮件给用户。输入：JSON字符串，格式：{"to":"邮箱","subject":"主题","body":"正文"}。',
            send_email, category="communication"
        )

    def handle_refund_request(
        self,
        user_name: str,
        order_id: str,
        reason: str,
        user_email: str,
    ) -> Dict[str, Any]:
        """处理一次退款申请，返回最终处理结果。"""

        print(f"\n{'='*60}")
        print(f"收到退款申请")
        print(f"用户: {user_name} | 订单: {order_id}")
        print(f"理由: {reason}")
        print(f"{'='*60}")

        self.history = []
        self._collected_info = {
            "user_name": user_name,
            "order_id": order_id,
            "reason": reason,
            "user_email": user_email,
        }

        # ── Phase 1: ReAct 主循环（收集信息并做初步决策）──────────
        result = self._react_loop(user_name, order_id, reason, user_email)

        if result is None:
            return self._fallback_escalate(user_email)

        decision = result.get("decision", "escalate")
        confidence = float(result.get("confidence", 0.0))

        print(f"\n📊 初步决策: {decision} | 置信度: {confidence:.2f}")

        # ── Phase 2: Reflection（置信度低时触发）─────────────────
        if confidence < CONFIDENCE_THRESHOLD:
            print(f"\n⚠️  置信度 {confidence:.2f} 低于阈值 {CONFIDENCE_THRESHOLD}，触发自我反思...")
            result = self._reflect(result, reason)
            decision = result.get("final_decision", decision)
            confidence = result.get("final_confidence", confidence)
            email_body = result.get("email_body", result.get("email_body", ""))
            print(f"✅ 反思后决策: {decision} | 置信度: {confidence:.2f}")
        else:
            email_body = result.get("email_body", "")

        # ── Phase 3: 发送邮件 ─────────────────────────────────────
        email_subject = result.get("email_subject", self._default_subject(decision))
        self._send_reply_email(user_email, email_subject, email_body)

        final_result = {
            "user": user_name,
            "order_id": order_id,
            "final_decision": decision,
            "confidence": confidence,
            "email_sent": True,
        }
        print(f"\n{'='*60}")
        print(f"处理完成: {final_result}")
        print(f"{'='*60}")
        return final_result

    def _react_loop(self, user_name, order_id, reason, user_email) -> Optional[Dict]:
        """ReAct 主循环：Thought → Action → Observation 直到 Finish。"""
        for step in range(1, self.max_steps + 1):
            print(f"\n--- ReAct 第 {step} 步 ---")

            tools_desc = self.tool_executor.getAvailableTools()
            history_str = "\n".join(self.history) if self.history else "（无，这是第一步）"

            prompt = REACT_PROMPT.format(
                system_prompt=SYSTEM_PROMPT,
                tools=tools_desc,
                user_name=user_name,
                order_id=order_id,
                reason=reason,
                user_email=user_email,
                history=history_str,
            )

            response = self._call_llm(prompt)
            if not response:
                break

            parsed = self._parse_json(response)
            if not parsed:
                print("  ❌ JSON 解析失败，跳过")
                break

            thought = parsed.get("thought", "")
            action = parsed.get("action", "").strip()

            if thought:
                print(f"  🤔 {thought}")

            if action == "Finish":
                print(f"  ✅ 达成最终决策")
                return parsed

            # 工具调用
            action_input = parsed.get("action_input", "").strip()
            print(f"  🎬 调用工具: {action}({action_input[:80]}...)" if len(action_input) > 80 else f"  🎬 调用工具: {action}({action_input})")

            tool_func = self.tool_executor.getTool(action)
            if tool_func is None:
                obs = f"工具 '{action}' 不存在，可用工具: {list(self.tool_executor.tools.keys())}"
            else:
                obs = tool_func(action_input)
                # 保存收集到的信息供 Reflection 使用
                if action == "QueryOrder":
                    self._collected_info["order_info"] = obs
                elif action == "QueryLogistics":
                    self._collected_info["logistics_info"] = obs
                elif action == "CheckRefundPolicy":
                    self._collected_info["policy_info"] = obs

            print(f"  👀 观察: {obs[:200]}{'...' if len(obs) > 200 else ''}")
            self.history.append(f"Action: {action}({action_input})")
            self.history.append(f"Observation: {obs[:1000]}")

        return None

    def _reflect(self, initial_result: Dict, reason: str) -> Dict:
        """Reflection 模块：低置信度时进行自我审查，给出更审慎的建议。"""
        prompt = REFLECTION_PROMPT.format(
            user_name=self._collected_info.get("user_name", ""),
            order_id=self._collected_info.get("order_id", ""),
            reason=reason,
            order_info=self._collected_info.get("order_info", "未获取"),
            logistics_info=self._collected_info.get("logistics_info", "未获取"),
            policy_info=self._collected_info.get("policy_info", "未获取"),
            decision=initial_result.get("decision", "unknown"),
            confidence=initial_result.get("confidence", 0.0),
            draft_reason=initial_result.get("thought", ""),
            threshold=CONFIDENCE_THRESHOLD,
        )

        response = self._call_llm(prompt)
        if not response:
            return initial_result

        parsed = self._parse_json(response)
        if not parsed:
            return initial_result

        print(f"  💭 反思: {parsed.get('reflection', '')}")
        return parsed

    def _send_reply_email(self, to: str, subject: str, body: str):
        """调用 SendEmail 工具发送邮件。"""
        print(f"\n--- 发送回复邮件 ---")
        email_params = json.dumps({"to": to, "subject": subject, "body": body}, ensure_ascii=False)
        tool_func = self.tool_executor.getTool("SendEmail")
        if tool_func:
            tool_func(email_params)

    def _call_llm(self, prompt: str) -> Optional[str]:
        messages = [{"role": "user", "content": prompt}]
        return self.llm.think(messages=messages) or None

    def _parse_json(self, text: str) -> Optional[Dict]:
        """三层容错 JSON 解析。"""
        for extractor in [
            lambda t: t.strip(),
            lambda t: re.search(r"```(?:json)?\s*([\s\S]*?)```", t).group(1) if re.search(r"```(?:json)?\s*([\s\S]*?)```", t) else None,
            lambda t: re.search(r"\{[\s\S]*\}", t).group(0) if re.search(r"\{[\s\S]*\}", t) else None,
        ]:
            try:
                candidate = extractor(text)
                if candidate:
                    return json.loads(candidate)
            except (json.JSONDecodeError, AttributeError):
                try:
                    if candidate:
                        return json.loads(candidate, strict=False)
                except Exception:
                    pass
        return None

    def _default_subject(self, decision: str) -> str:
        subjects = {
            "approve": "您的退款申请已批准 - 请查收",
            "reject": "关于您的退款申请的重要通知",
            "conditional": "您的退款申请需要补充材料",
            "escalate": "您的退款申请已转交专属客服处理",
        }
        return subjects.get(decision, "关于您的订单处理结果通知")

    def _fallback_escalate(self, user_email: str) -> Dict:
        """兜底：处理失败时升级到人工。"""
        body = (
            "尊敬的用户，您好！\n\n"
            "感谢您联系我们的客服团队。\n"
            "由于您的申请情况较为特殊，我们已将您的案件转交给专属客服专员处理。\n"
            "专员将在1个工作日内与您取得联系，请保持手机畅通。\n\n"
            "给您带来的不便深表歉意，感谢您的耐心等待！\n\n"
            "祝好，\n小惠 客服团队"
        )
        self._send_reply_email(user_email, "您的退款申请已转交专属客服处理", body)
        return {"final_decision": "escalate", "confidence": 1.0, "email_sent": True}


# ============================================================
# 主函数：测试三种场景
# ============================================================

if __name__ == "__main__":
    try:
        llm = HelloAgentsLLM()
    except Exception as e:
        print(f"初始化 LLM 客户端失败: {e}")
        exit()

    agent = CustomerServiceAgent(llm, max_steps=8)

    # 场景1：7天内无理由退货（高置信度，直接批准）
    print("\n" + "★"*20 + " 场景1：7天内无理由退货 " + "★"*20)
    agent.handle_refund_request(
        user_name="张三",
        order_id="ORD-2024-001",
        reason="收到商品后发现不喜欢这款颜色，想退货",
        user_email="zhangsan@example.com",
    )

    # 场景2：超期边界情况（低置信度，触发 Reflection）
    print("\n" + "★"*20 + " 场景2：超期边界，触发反思 " + "★"*20)
    agent.handle_refund_request(
        user_name="王五",
        order_id="ORD-2024-003",
        reason="机械键盘收到后一直有按键卡顿问题，一直以为是手法问题，最近才确认是质量问题",
        user_email="wangwu@example.com",
    )

    # 场景3：商品在途，取消订单（高置信度，批准）
    print("\n" + "★"*20 + " 场景3：商品在途，申请取消 " + "★"*20)
    agent.handle_refund_request(
        user_name="李四",
        order_id="ORD-2024-002",
        reason="下单后临时变更，不需要了，想取消订单退款",
        user_email="lisi@example.com",
    )
