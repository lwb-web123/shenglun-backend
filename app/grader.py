# -*- coding: utf-8 -*-
"""
申论作答评分模块。

两条链路：
1. grade_with_llm()   —— 配置了 DEEPSEEK_API_KEY 时调用大模型，五档定档 + 逐点计分
2. grade_with_rules() —— 未配置 / 调用失败时的规则引擎降级方案（关键词覆盖率 + 结构 + 字数）

grade_answer() 是对外统一入口，自动决定走哪条，并保证一定返回结果。
"""
import json
import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)

# 五档定档制：以满分百分比划档，对应公考申论常用档次描述
GRADE_BANDS = [
    (0.85, "一档", "立意准确、要点齐全、逻辑严密，属优秀卷。"),
    (0.70, "二档", "要点基本齐全、表述较清晰，中上水平。"),
    (0.55, "三档", "覆盖了主要要点但存在展开不足或逻辑跳跃，中等水平。"),
    (0.35, "四档", "要点缺失较多、表述空泛，需系统补强。"),
    (0.00, "五档", "偏题或几乎未命中采分点，建议从审题和材料精读重练。"),
]


def score_to_grade(ratio: float) -> tuple:
    """按得分率返回 (档次名, 档次说明)。"""
    for threshold, name, desc in GRADE_BANDS:
        if ratio >= threshold:
            return name, desc
    return "五档", GRADE_BANDS[-1][2]


# ---------------------------------------------------------------- 规则引擎

def _hit_keywords(answer: str, keywords: list) -> list:
    """匹配采分点：整体命中，或关键片段覆盖足够比例才算命中。

    短关键词（≤4 字）本身就是核心词，命中任一 2 字片即可；
    长关键词（≥5 字）往往是复合表述（如「一小区一方案」「居民监督评价」），
    要求命中片段占比达 50% 以上，避免只提到「居民」就误判覆盖「居民监督评价」。
    """
    hits = []
    for kw in keywords:
        if not kw:
            continue
        # 1) 整体命中
        if kw in answer:
            hits.append(kw)
            continue
        # 2) 按分隔符拆分后的完整词片命中
        pieces = [p for p in re.split(r"[\s、，,/]+", kw) if len(p) >= 2]
        if pieces and any(p in answer for p in pieces):
            hits.append(kw)
            continue
        # 3) 2 字滑动窗口部分命中
        if len(kw) < 3:
            continue
        windows = [kw[i:i + 2] for i in range(len(kw) - 1)]
        matched = [w for w in windows if w in answer]
        if not matched:
            continue
        if len(kw) <= 4:
            # 短关键词：任一窗口命中即算覆盖（「加装电梯」→「电梯」）
            hits.append(kw)
        else:
            # 长关键词：要求命中窗口占比过半，且至少 2 个窗口
            ratio = len(matched) / len(windows)
            if len(matched) >= 2 and ratio >= 0.5:
                hits.append(kw)
    return hits


def _check_format(answer: str, checks: list) -> list:
    """
    应用文格式要素检查。返回 [(要素名, 是否满足), ...]
    对应六种失分模式中的「⑤ 格式不当」。
    """
    results = []
    for item in checks:
        pattern = item.get("pattern")
        if not pattern:
            continue
        try:
            ok = re.search(pattern, answer, re.M) is not None
        except re.error:
            logger.warning("格式检查正则无效：%s", pattern)
            ok = False
        results.append((item.get("name", pattern), ok))
    return results


def grade_with_rules(question: dict, answer: str) -> dict:
    """
    规则引擎降级评分。

    普通题（归纳概括/综合分析/提出对策/申发论述）：
      - 采分点覆盖率 60% + 结构条理 20% + 字数达标 20%
    应用文题（题目带 format_checks，如贯彻执行）：
      - 采分点覆盖率 50% + 格式要素 25% + 结构条理 10% + 字数达标 15%
    """
    keywords = question.get("keywords") or []
    format_checks = question.get("format_checks") or []
    max_score = float(question.get("max_score") or 15)
    limit = int(question.get("word_limit") or 0)
    text = (answer or "").strip()

    if not text:
        return {
            "score": 0.0,
            "max_score": max_score,
            "grade": "五档",
            "comment": "未检测到作答内容，请重新提交。",
            "engine": "rule",
            "detail": {"hit": [], "missed": keywords, "coverage": 0.0, "format": []},
        }

    # 1) 采分点覆盖
    hits = _hit_keywords(text, keywords)
    coverage = len(hits) / len(keywords) if keywords else 0.5

    # 覆盖率修正：字数严重不足时，「点到关键词」不等于「答清楚要点」。
    # 按篇幅达成度给覆盖率封顶，避免几个词堆砌就拿到满分。
    raw_len = len(text)
    base_target = limit if limit > 0 else max(100, int(max_score * 15))
    if base_target > 0:
        achieved = min(1.0, raw_len / base_target)
        if achieved < 1.0:
            # 篇幅达成度越低，覆盖率越受限（最低压到 60%）
            coverage = coverage * (0.6 + 0.4 * achieved)

    missed = [k for k in keywords if k not in hits]

    # 2) 结构条理：出现 1./一/（1）/首先 等分条标记越多越好
    markers = re.findall(r"[（(]?[一二三四五六七八九十][）).、]|[（(][1-9][）)]|[1-9][.、]|首先|其次|再次|最后|一是|二是|三是", text)
    # 议论文/大作文常用「段首分论点 + 段落」结构，没有「一、二、三」也是规范的。
    # 用空行分段数 + 段首中心句（以句号结尾的短句开头）作为等效结构信号。
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paragraphs) <= 1:
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    struct = min(max(len(markers) / 4.0, len(paragraphs) / 4.0), 1.0)

    # 3) 字数：过短或超限都扣分
    #    应用文的字数是「上限」约束且格式要素另占篇幅，下限放宽到 25%；
    #    其他题型（找点类）下限保持 40%，写太少通常意味着找点不全。
    length = len(text)
    min_ratio = 0.25 if format_checks else 0.4
    length_target = None
    # 自由批改没有题干字数限制：按分值推算合理下限（每分约 15 字，最少 100 字），
    # 写得多不扣分，只对写得太少扣分。
    if limit <= 0 and question.get("free_mode"):
        length_target = max(100, int(max_score * 15))
        len_score = min(1.0, max(0.3, length / length_target))
    elif limit <= 0:
        len_score = 1.0
    elif length > limit:
        len_score = max(0.4, 1.0 - (length - limit) / max(limit, 1) * 0.6)
    elif length < limit * min_ratio:
        len_score = max(0.3, length / (limit * min_ratio))
    else:
        len_score = 1.0

    # 4) 应用文格式要素（仅贯彻执行等文种题有）
    fmt_results = _check_format(text, format_checks) if format_checks else []
    fmt_score = (
        sum(1 for _, ok in fmt_results if ok) / len(fmt_results) if fmt_results else None
    )

    # 自由批改模式：无标准答案，题面关键词不能当采分点，改评「作答规范度」
    coverage_note = ""
    if question.get("free_mode"):
        if len(keywords) < 3:
            # 题面可提取的实质关键词过少（如「请谈谈你的理解」），贴合度无法可靠评估，按中性计
            coverage = 0.5
            coverage_note = "（题面关键词过少，按中性计）"
        ratio = struct * 0.50 + len_score * 0.30 + coverage * 0.20
    elif fmt_score is None:
        ratio = coverage * 0.6 + struct * 0.2 + len_score * 0.2
    else:
        ratio = coverage * 0.5 + fmt_score * 0.25 + struct * 0.10 + len_score * 0.15

    ratio = max(0.0, min(ratio, 1.0))
    score = round(max_score * ratio, 1)
    grade, band_desc = score_to_grade(ratio)

    tips = []
    if question.get("free_mode"):
        # 应用文（倡议书、通知、讲话稿等）本身是连续行文，不该强求「一、二、三」分条
        is_essay = any(k in (question.get("material") or "") for k in ("倡议书", "通知", "公开信", "讲话稿", "简报", "报告", "请示", "函", "方案", "文章", "自拟题目"))
        if struct < 0.5 and not is_essay:
            tips.append("建议分条作答，用「一、二、三」或「1. 2. 3.」明确层次，阅卷按点给分。")
        if len_score < 0.7:
            target_text = f"（本题建议不少于 {length_target} 字）" if length_target else ""
            tips.append(
                f"作答仅 {length} 字，篇幅偏薄{target_text}，"
                "每条要点建议补齐「谁+做什么+怎么做」。"
            )
        if coverage < 0.10:
            tips.append("作答与题目核心词关联较弱，注意紧扣题干关键词作答。")
        if not tips:
            tips.append("作答结构清晰、紧扣题意，可继续对照参考答案打磨表述。")
    else:
        if missed:
            tips.append("未覆盖的采分点：" + "、".join(missed[:5]))
        fmt_missing = [name for name, ok in fmt_results if not ok]
        if fmt_missing:
            tips.append("应用文格式缺失：" + "、".join(fmt_missing) + "（文种格式是贯彻执行题的硬性得分项）")
        if struct < 0.5:
            tips.append("建议分条作答，用「一、二、三」或「1. 2. 3.」明确层次。")
        if limit and length > limit:
            tips.append(f"作答 {length} 字，超出 {limit} 字限制，需精简表述。")
        if limit and length < limit * min_ratio:
            tips.append(f"作答仅 {length} 字，展开明显不足，每条要点补齐「谁+做什么+怎么做」。")

    comment = (
        f"【规则引擎评分 · {grade}】{band_desc}\n"
        + (f"作答规范度评估：结构 {struct:.0%}、字数充分度 {len_score:.0%}、题意贴合度 {coverage:.0%}{coverage_note}\n" if question.get("free_mode") else
           f"采分点命中 {len(hits)}/{len(keywords)}（覆盖率 {coverage:.0%}）"
           + (f"；格式要素 {len(fmt_results) - len(fmt_missing)}/{len(fmt_results)}" if fmt_results else "")
           + "。\n")
        + ("改进建议：\n" + "\n".join(f"- {t}" for t in tips) if tips else "要点覆盖较好，继续保持。")
    )

    return {
        "score": score,
        "max_score": max_score,
        "grade": grade,
        "comment": comment,
        "engine": "rule",
        "detail": {
            "hit": hits,
            "missed": missed,
            "coverage": round(coverage, 3),
            "format": [{"name": n, "ok": ok} for n, ok in fmt_results],
        },
    }


# ---------------------------------------------------------------- 大模型批改

_SYSTEM_PROMPT = """你是资深公务员申论阅卷专家，采用「五档定档制 + 逐点计分」评分。
评分要求：
1. 先依据采分点逐条判定考生答案是否命中（命中/部分命中/未命中），累计得分。
2. 再按总分档位定档：一档(≥85%)、二档(70%-85%)、三档(55%-70%)、四档(35%-55%)、五档(<35%)。
3. 点评需指出最关键的 2-3 个失分原因，并给出可执行的改进方法，不要空泛鼓励。
4. 严格只输出 JSON，不要输出任何解释性文字或 Markdown 代码块标记。

输出 JSON 结构：
{"score": 数字, "grade": "一档|二档|三档|四档|五档", "comment": "字符串点评，可用\\n换行", "points": [{"keyword":"采分点","status":"命中|部分命中|未命中","note":"简短说明"}]}"""


def _build_user_prompt(question: dict, answer: str) -> str:
    parts = [
        f"【题型】{question.get('type', '')}",
        f"【满分】{question.get('max_score', 15)} 分",
        f"【字数要求】不超过 {question.get('word_limit', '-')} 字",
        f"【给定资料】\n{question.get('material', '')}",
        f"【题目】\n{question.get('prompt', question.get('title', ''))}",
        "【采分点】\n" + "\n".join(f"- {k}" for k in (question.get("keywords") or [])),
    ]

    # 应用文题额外告知格式要素，避免模型忽略文种格式这一硬性得分项
    fmt_checks = question.get("format_checks") or []
    if fmt_checks:
        parts.append(
            "【应用文格式要素】（缺一不可，格式不完整应显著扣分）\n"
            + "\n".join(f"- {c.get('name', '')}" for c in fmt_checks)
        )

    parts.append(f"【考生答案】\n{answer.strip()}\n\n请批改并只输出 JSON。")
    return "\n\n".join(parts)


def _extract_json(raw: str) -> Optional[dict]:
    """模型偶尔会包一层 ```json ... ```，这里做容错解析。"""
    if not raw:
        return None
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", text, re.S)
        if brace:
            text = brace.group(0)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        logger.warning("大模型返回内容无法解析为 JSON：%s", raw[:300])
        return None


def grade_with_llm(app, question: dict, answer: str) -> Optional[dict]:
    """
    调用 DeepSeek（OpenAI 兼容协议）批改。
    成功返回评分 dict（engine="llm"），任何异常返回 None，由上层降级到规则引擎。
    """
    api_key = app.config.get("DEEPSEEK_API_KEY")
    if not api_key:
        return None

    try:
        import requests
    except ImportError:
        logger.warning("requests 未安装，跳过大模型批改")
        return None

    base_url = app.config["DEEPSEEK_BASE_URL"]
    payload = {
        "model": app.config["DEEPSEEK_MODEL"],
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(question, answer)},
        ],
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
    }

    try:
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=app.config["LLM_TIMEOUT"],
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
    except Exception as exc:  # 网络/鉴权/限流/超时，全部降级
        logger.warning("大模型批改失败，降级到规则引擎：%s", exc)
        return None

    data = _extract_json(content)
    if not data:
        return None

    max_score = float(question.get("max_score") or 15)
    try:
        score = float(data.get("score", 0))
    except (TypeError, ValueError):
        score = 0.0
    score = max(0.0, min(score, max_score))

    grade = data.get("grade") or score_to_grade(score / max_score if max_score else 0)[0]
    comment = (data.get("comment") or "").strip() or "模型未返回点评内容。"

    points = data.get("points")
    if isinstance(points, list) and points:
        lines = "\n".join(
            f"- [{p.get('status', '未命中')}] {p.get('keyword', '')}：{p.get('note', '')}"
            for p in points
            if isinstance(p, dict)
        )
        comment = f"{comment}\n\n【逐点计分】\n{lines}"

    return {
        "score": round(score, 1),
        "max_score": max_score,
        "grade": grade,
        "comment": comment,
        "engine": "llm",
        "detail": {"points": points},
    }


# ---------------------------------------------------------------- 统一入口

def grade_answer(app, question: dict, answer: str) -> dict:
    """优先 Function Calling 版大模型，其次普通大模型，最后规则引擎降级。"""
    result = grade_with_llm_agent(app, question, answer)
    if result is not None:
        return result
    result = grade_with_llm(app, question, answer)
    if result is not None:
        return result
    logger.info("使用规则引擎评分（question_id=%s）", question.get("id"))
    return grade_with_rules(question, answer)



# ---------------------------------------------------------------- Function Calling（工具调用）

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "在申论知识库中检索与题目主题相关的政策文件、范文要点或参考表述，"
                "用于辅助判断考生答案的采分点是否命中、表述是否规范。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索关键词，建议使用题目主题词，如「老旧小区改造」「基层减负」「垃圾分类」。",
                    }
                },
                "required": ["query"],
            },
        },
    }
]


def _run_search_tool(query: str) -> str:
    """执行知识库检索工具，返回给模型的文本片段。"""
    try:
        from .knowledge_base import search
        items = search(query, top_k=3)
    except Exception as exc:
        logger.warning("知识库检索失败：%s", exc)
        return "（知识库检索失败，无参考材料）"
    if not items:
        return "（知识库中未检索到相关材料）"
    return "\n".join(f"【{it.get('title', '')}】{it.get('content', '')}" for it in items)


def grade_with_llm_agent(app, question: dict, answer: str) -> Optional[dict]:
    """Function Calling 版批改：让模型自主决定是否先检索知识库再批改。"""
    api_key = app.config.get("DEEPSEEK_API_KEY")
    if not api_key:
        return None

    try:
        import requests
    except ImportError:
        logger.warning("requests 未安装，跳过 Function Calling 批改")
        return None

    base_url = app.config["DEEPSEEK_BASE_URL"]
    model = app.config["DEEPSEEK_MODEL"]
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    system = _SYSTEM_PROMPT + (
        "\n\n你拥有一个工具：search_knowledge_base（检索申论知识库）。"
        "批改前，若参考相关范文或政策材料有助于更准确地判定采分点，请先调用该工具；"
        "若题目信息已足够，也可以直接输出评分 JSON。"
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": _build_user_prompt(question, answer)},
    ]

    # 第一轮：模型决定是否调用工具（带 tools 时不强制 JSON 格式）
    try:
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers=headers,
            json={
                "model": model,
                "messages": messages,
                "tools": _TOOLS,
                "tool_choice": "auto",
                "temperature": 0.2,
            },
            timeout=app.config["LLM_TIMEOUT"],
        )
        resp.raise_for_status()
        msg = resp.json()["choices"][0]["message"]
    except Exception as exc:
        logger.warning("Function Calling 第一轮失败，降级：%s", exc)
        return None

    tool_calls = msg.get("tool_calls") or []
    used_tool = False

    if tool_calls:
        used_tool = True
        messages.append({
            "role": "assistant",
            "content": msg.get("content"),
            "tool_calls": tool_calls,
        })
        for tc in tool_calls:
            fn = tc.get("function") or {}
            name = fn.get("name")
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            query = args.get("query") or question.get("title") or ""
            tool_result = _run_search_tool(query) if name == "search_knowledge_base" else f"未知工具：{name}"
            messages.append({
                "role": "tool",
                "tool_call_id": tc.get("id") or "call_1",
                "content": tool_result,
            })

        # 第二轮：结合检索结果输出最终评分 JSON
        try:
            resp2 = requests.post(
                f"{base_url}/chat/completions",
                headers=headers,
                json={
                    "model": model,
                    "messages": messages,
                    "temperature": 0.2,
                    "response_format": {"type": "json_object"},
                },
                timeout=app.config["LLM_TIMEOUT"],
            )
            resp2.raise_for_status()
            content = resp2.json()["choices"][0]["message"]["content"]
        except Exception as exc:
            logger.warning("Function Calling 第二轮失败，降级：%s", exc)
            return None
    else:
        content = msg.get("content") or ""

    data = _extract_json(content)
    if not data:
        return None

    max_score = float(question.get("max_score") or 15)
    try:
        score = float(data.get("score", 0))
    except (TypeError, ValueError):
        score = 0.0
    score = max(0.0, min(score, max_score))

    grade = data.get("grade") or score_to_grade(score / max_score if max_score else 0)[0]
    comment = (data.get("comment") or "").strip() or "模型未返回点评内容。"

    points = data.get("points")
    if isinstance(points, list) and points:
        lines = "\n".join(
            f"- [{p.get('status', '未命中')}] {p.get('keyword', '')}：{p.get('note', '')}"
            for p in points
            if isinstance(p, dict)
        )
        comment = f"{comment}\n\n【逐点计分】\n{lines}"

    if used_tool:
        comment = "【已调用知识库检索工具辅助批改】\n" + comment

    return {
        "score": round(score, 1),
        "max_score": max_score,
        "grade": grade,
        "comment": comment,
        "engine": "llm-agent",
        "detail": {"points": points, "used_tool": used_tool},
    }