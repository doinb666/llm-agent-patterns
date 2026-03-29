from dotenv import load_dotenv
load_dotenv()

import os
import ast
import operator
import numpy as np
from serpapi import SerpApiClient
from typing import Dict, Any, Callable, Optional

# 本地嵌入模型路径
_BGE_MODEL_PATH = "/data0/XLT/LLM_model/bge-small-zh-v1.5"
_bge_model = None  # 懒加载，首次调用时初始化

def _get_bge_model():
    """懒加载 sentence-transformers 本地 bge 模型。"""
    global _bge_model
    if _bge_model is None:
        from sentence_transformers import SentenceTransformer
        print(f"📦 正在加载本地嵌入模型: {_BGE_MODEL_PATH}")
        _bge_model = SentenceTransformer(_BGE_MODEL_PATH)
    return _bge_model


# ── 工具函数 ──────────────────────────────────────────────────────────────────

def search(query: str) -> str:
    """
    一个基于SerpApi的实战网页搜索引擎工具。
    它会智能地解析搜索结果，优先返回直接答案或知识图谱信息。
    """
    print(f"🔍 正在执行 [SerpApi] 网页搜索: {query}")
    try:
        api_key = os.getenv("SERPAPI_API_KEY")
        if not api_key:
            return "错误：SERPAPI_API_KEY 未在 .env 文件中配置。"

        params = {
            "engine": "google",
            "q": query,
            "api_key": api_key,
            "gl": "cn",
            "hl": "zh-cn",
        }

        client = SerpApiClient(params)
        results = client.get_dict()

        if "answer_box_list" in results:
            return "\n".join(results["answer_box_list"])
        if "answer_box" in results and "answer" in results["answer_box"]:
            return results["answer_box"]["answer"]
        if "knowledge_graph" in results and "description" in results["knowledge_graph"]:
            return results["knowledge_graph"]["description"]
        if "organic_results" in results and results["organic_results"]:
            snippets = [
                f"[{i+1}] {res.get('title', '')}\n{res.get('snippet', '')}"
                for i, res in enumerate(results["organic_results"][:3])
            ]
            return "\n\n".join(snippets)

        return f"对不起，没有找到关于 '{query}' 的信息。"

    except Exception as e:
        return f"搜索时发生错误: {e}"


# 安全计算器：只允许数学运算节点，拒绝任意代码执行
_ALLOWED_OPERATORS = {
    ast.Add:      operator.add,
    ast.Sub:      operator.sub,
    ast.Mult:     operator.mul,
    ast.Div:      operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod:      operator.mod,
    ast.Pow:      operator.pow,
    ast.USub:     operator.neg,
    ast.UAdd:     operator.pos,
}

def _safe_eval(node: ast.AST) -> float:
    """递归求值 AST 节点，只允许数字和四则运算/幂运算。"""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError(f"不支持的运算符: {op_type.__name__}")
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        if op_type is ast.Div and right == 0:
            raise ZeroDivisionError("除数不能为零")
        return _ALLOWED_OPERATORS[op_type](left, right)
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError(f"不支持的一元运算符: {op_type.__name__}")
        return _ALLOWED_OPERATORS[op_type](_safe_eval(node.operand))
    raise ValueError(
        f"不允许的表达式类型: {type(node).__name__}，只支持数字和 + - * / // % ** 运算"
    )


def calculate(expression: str) -> str:
    """
    安全的数学表达式计算器。
    支持 + - * / // % ** 和括号，自动识别中文符号 × ÷ （）。
    拒绝任何非数学代码执行。
    示例: (123 + 456) * 789 / 12
    """
    print(f"🧮 正在计算: {expression}")
    # 将常见中文/全角符号替换为标准 ASCII
    expression = (expression
                  .replace("×", "*").replace("÷", "/")
                  .replace("（", "(").replace("）", ")")
                  .replace("，", "").replace(",", "")
                  .strip())
    try:
        tree = ast.parse(expression, mode="eval")
        result = _safe_eval(tree)
        if isinstance(result, float) and result.is_integer():
            return str(int(result))
        return str(round(result, 10)).rstrip("0").rstrip(".")
    except ZeroDivisionError as e:
        return f"计算错误：{e}"
    except (ValueError, SyntaxError) as e:
        return f"表达式无效：{e}。请只输入数学表达式，如 (123 + 456) * 789 / 12"
    except Exception as e:
        return f"计算时发生未知错误：{e}"


# ── ToolExecutor ──────────────────────────────────────────────────────────────

class ToolExecutor:
    """
    工具执行器：管理、检索和执行工具。

    新增能力：
    - category 分类注册，支持按类别获取工具子集
    - searchTools() 关键词检索（可升级为向量检索）
    - recordFailure() / resetFailures() / buildFailureGuidance() 失败引导机制
    """

    def __init__(self):
        self.tools: Dict[str, Dict[str, Any]] = {}
        self._failure_counts: Dict[str, int] = {}
        self._embeddings: Dict[str, np.ndarray] = {}

    def _embed(self, text: str) -> np.ndarray:
        """用本地 bge 模型计算文本嵌入向量并归一化。"""
        model = _get_bge_model()
        vec = model.encode(text, normalize_embeddings=True)
        return vec.astype(np.float32)

    def registerTool(self, name: str, description: str, func: Callable,
                     category: str = "general"):
        """注册工具，同时预计算描述的嵌入向量供语义检索使用。"""
        if name in self.tools:
            print(f"警告：工具 '{name}' 已存在，将被覆盖。")
        self.tools[name] = {
            "description": description,
            "func": func,
            "category": category,
        }
        # 预计算嵌入向量（注册时一次性完成，推理时直接查表）
        try:
            self._embeddings[name] = self._embed(f"{name}: {description}")
        except Exception as e:
            print(f"⚠️  工具 '{name}' 嵌入向量计算失败，将退回字符串匹配: {e}")
            self._embeddings.pop(name, None)
        print(f"工具 '{name}' 已注册。[分类: {category}]")

    def getTool(self, name: str) -> Optional[Callable]:
        """根据名称获取工具函数，不存在返回 None。"""
        return self.tools.get(name, {}).get("func")

    def getAvailableTools(self) -> str:
        """获取所有可用工具的格式化描述，供注入 prompt 使用。"""
        return "\n".join([
            f"- {name} [{info['category']}]: {info['description']}"
            for name, info in self.tools.items()
        ])

    def getToolsByCategory(self, category: str) -> Dict[str, Dict]:
        """
        按分类获取工具子集。
        工具数量大时，可只把当前任务相关分类的工具注入 prompt，节省 token。
        """
        return {
            name: info for name, info in self.tools.items()
            if info["category"] == category
        }

    def searchTools(self, query: str, top_k: int = 3) -> str:
        """
        语义向量检索：用 query 的嵌入向量与所有工具描述做余弦相似度排序，
        返回 Top-K 最相关工具的描述。
        若嵌入向量不可用（API 失败），自动退回字符串关键词匹配。
        接口签名与原版保持一致，调用方无需修改。
        """
        # 有向量的工具集合
        names_with_vec = [n for n in self.tools if n in self._embeddings]

        if not names_with_vec:
            # 退回字符串匹配
            kw = query.lower()
            matched = [
                f"- {n}: {self.tools[n]['description']}"
                for n in self.tools
                if kw in n.lower() or kw in self.tools[n]["description"].lower()
            ]
            return "\n".join(matched) if matched else "未找到匹配的工具。"

        try:
            query_vec = self._embed(query)
        except Exception as e:
            print(f"⚠️  query 嵌入失败，退回字符串匹配: {e}")
            kw = query.lower()
            matched = [
                f"- {n}: {self.tools[n]['description']}"
                for n in self.tools
                if kw in n.lower() or kw in self.tools[n]["description"].lower()
            ]
            return "\n".join(matched) if matched else "未找到匹配的工具。"

        # 余弦相似度（向量已归一化，直接点积）
        scores = {
            name: float(np.dot(query_vec, self._embeddings[name]))
            for name in names_with_vec
        }
        top_names = sorted(scores, key=lambda n: scores[n], reverse=True)[:top_k]
        return "\n".join(
            f"- {n} (相似度:{scores[n]:.3f}): {self.tools[n]['description']}"
            for n in top_names
        )

    # ── 失败引导机制 ──────────────────────────────────────────────────────────

    def recordFailure(self, tool_name: str) -> int:
        """记录一次工具调用失败，返回当前连续失败次数。"""
        key = tool_name if tool_name else "__invalid__"
        self._failure_counts[key] = self._failure_counts.get(key, 0) + 1
        return self._failure_counts[key]

    def resetFailures(self, tool_name: str):
        """工具调用成功后重置该工具的失败计数。"""
        self._failure_counts.pop(tool_name, None)

    def getTotalFailures(self) -> int:
        """返回所有工具的累计失败总次数。"""
        return sum(self._failure_counts.values())

    def buildFailureGuidance(self, tool_name: str, error_reason: str) -> str:
        """
        构造写入 history 的失败引导信息，帮助模型在下一步自我纠正。
        """
        available = ", ".join(self.tools.keys())
        count = self._failure_counts.get(
            tool_name if tool_name else "__invalid__", 1
        )
        return (
            f"[工具调用失败 第{count}次] 原因：{error_reason}。"
            f"当前可用工具为：{available}。"
            f"请重新选择正确的工具名称和合法的输入参数。"
        )


# ── 使用示例 ──────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    toolExecutor = ToolExecutor()

    toolExecutor.registerTool(
        "Search",
        "网页搜索引擎。用于查询时事、事实等知识库中没有的信息。",
        search, category="search",
    )
    toolExecutor.registerTool(
        "Calculate",
        "数学计算器。用于精确计算数学表达式，支持 + - * / // % ** 和括号。",
        calculate, category="math",
    )
    toolExecutor.registerTool(
        "Translate",
        "翻译工具。将文本翻译成指定语言，如中文、英文、日文等。",
        lambda x: f"[翻译结果占位] {x}", category="language",
    )
    toolExecutor.registerTool(
        "WeatherQuery",
        "天气查询工具。根据城市名称查询当前天气和未来几天的预报。",
        lambda x: f"[天气结果占位] {x}", category="search",
    )
    toolExecutor.registerTool(
        "CodeRunner",
        "代码执行工具。运行 Python 代码片段并返回输出结果，用于验证逻辑。",
        lambda x: f"[执行结果占位] {x}", category="dev",
    )

    print("\n--- 所有可用工具 ---")
    print(toolExecutor.getAvailableTools())

    print("\n--- 向量语义检索测试（Top-2）---")
    queries = [
        "我想算一道数学题",
        "帮我查一下最新新闻",
        "我想知道明天会不会下雨",
        "把这句话翻成英文",
    ]
    for q in queries:
        print(f"\n  查询: 「{q}」")
        print(f"  结果:\n  {toolExecutor.searchTools(q, top_k=2)}")

    print("\n--- 计算器安全性测试 ---")
    cases = [
        "(123 + 456) * 789 / 12",
        "(123 + 456) × 789 ÷ 12",
        "2 ** 10",
        "10 / 0",
        "__import__('os').system('ls')",
    ]
    for expr in cases:
        print(f"  {expr!r:50s} => {calculate(expr)}")
