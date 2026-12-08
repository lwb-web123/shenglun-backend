# -*- coding: utf-8 -*-
"""RESTful API 路由"""
import logging

from flask import Blueprint, current_app, g, jsonify, request

from .auth import (
    current_user_optional,
    create_token,
    hash_password,
    login_required,
    verify_password,
)
from .grader import grade_answer
from .models import AnswerRecord, User, db
from .questions import get_question, get_sprint_plan, random_hot_topic, random_question
from . import embedding
from .knowledge_base import get_categories, get_stats, search

logger = logging.getLogger(__name__)

api = Blueprint("api", __name__, url_prefix="/api")


# ------------------------------------------------------------------ 工具

def _json_body() -> dict:
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def _fail(message: str, status: int = 400):
    return jsonify({"ok": False, "error": message}), status


# ------------------------------------------------------------------ 健康检查

@api.get("/health")
def health():
    """探活接口，前端可先调它判断后端是否在线。"""
    return jsonify({
        "ok": True,
        "service": "shenglun-backend",
        "llm_enabled": bool(current_app.config.get("DEEPSEEK_API_KEY")),
    })


# ------------------------------------------------------------------ 注册 / 登录

@api.post("/register")
def register():
    body = _json_body()
    username = (body.get("username") or "").strip()
    password = body.get("password") or ""

    if not username or not password:
        return _fail("用户名和密码不能为空")
    if not (3 <= len(username) <= 20):
        return _fail("用户名长度需在 3-20 个字符之间")
    if len(password) < 6:
        return _fail("密码长度至少 6 位")
    if User.query.filter_by(username=username).first():
        return _fail("该用户名已被注册", 409)

    user = User(username=username, password_hash=hash_password(password))
    db.session.add(user)
    db.session.commit()

    return jsonify({
        "ok": True,
        "token": create_token(user.id),
        "user": user.to_dict(),
    }), 201


@api.post("/login")
def login():
    body = _json_body()
    username = (body.get("username") or "").strip()
    password = body.get("password") or ""

    if not username or not password:
        return _fail("用户名和密码不能为空")

    user = User.query.filter_by(username=username).first()
    # 用户不存在与密码错误返回同一提示，避免账号枚举
    if user is None or not verify_password(password, user.password_hash):
        return _fail("用户名或密码错误", 401)

    return jsonify({
        "ok": True,
        "token": create_token(user.id),
        "user": user.to_dict(),
    })


# ------------------------------------------------------------------ 每日任务

@api.get("/daily-task")
def daily_task():
    """
    随机推送一道练习题。
    已登录时会排除该用户最近做过的题目，避免连续重复。
    """
    user = current_user_optional()
    exclude_ids = []
    if user:
        recent = (
            db.session.query(AnswerRecord.question_id)
            .filter(AnswerRecord.user_id == user.id)
            .order_by(AnswerRecord.submitted_at.desc())
            .limit(3)
            .all()
        )
        exclude_ids = [r[0] for r in recent]

    q = random_question(exclude_ids=exclude_ids)
    return jsonify({
        "ok": True,
        "question": {
            "id": q["id"],
            "type": q["type"],
            "title": q["title"],
            "material": q["material"],
            "prompt": q["prompt"],
            "max_score": q["max_score"],
            "word_limit": q["word_limit"],
        },
    })


# ------------------------------------------------------------------ 提交作答

@api.post("/submit-answer")
@login_required
def submit_answer():
    """接收答案 → 大模型批改（未配置则规则引擎降级）→ 落库 → 返回分数与点评。"""
    body = _json_body()
    question_id = (body.get("question_id") or "").strip()
    answer_text = body.get("answer") or body.get("answer_text") or ""

    if not question_id:
        return _fail("缺少 question_id")
    if not str(answer_text).strip():
        return _fail("作答内容不能为空")

    question = get_question(question_id)
    if question is None:
        return _fail(f"题目不存在：{question_id}", 404)

    result = grade_answer(current_app, question, str(answer_text))

    record = AnswerRecord(
        user_id=g.user.id,
        question_id=question["id"],
        question_type=question.get("type"),
        question_title=question.get("title"),
        answer_text=str(answer_text).strip(),
        score=result["score"],
        max_score=result["max_score"],
        grade=result.get("grade"),
        comment=result.get("comment"),
        engine=result.get("engine", "rule"),
    )
    db.session.add(record)
    db.session.commit()

    return jsonify({
        "ok": True,
        "record": record.to_dict(),
        "score": result["score"],
        "max_score": result["max_score"],
        "grade": result.get("grade"),
        "comment": result.get("comment"),
        "engine": result.get("engine"),
        "detail": result.get("detail"),
    }), 201


# ------------------------------------------------------------------ 历史记录

@api.get("/history")
@login_required
def history():
    """返回当前用户的作答记录，倒序，支持 ?limit=20 与 ?question_type=归纳概括。"""
    try:
        limit = int(request.args.get("limit", 20))
    except ValueError:
        limit = 20
    limit = max(1, min(limit, 100))

    query = AnswerRecord.query.filter_by(user_id=g.user.id)
    q_type = request.args.get("question_type")
    if q_type:
        query = query.filter(AnswerRecord.question_type == q_type)

    records = query.order_by(AnswerRecord.submitted_at.desc()).limit(limit).all()

    all_records = AnswerRecord.query.filter_by(user_id=g.user.id).all()
    total = len(all_records)
    avg_score = (
        round(sum(r.score for r in all_records) / total, 2) if total else 0.0
    )

    # 各题型平均分，前端画雷达图 / 弱项分析可直接用
    by_type = {}
    for r in all_records:
        key = r.question_type or "未分类"
        bucket = by_type.setdefault(key, {"count": 0, "sum": 0.0, "max_score": r.max_score})
        bucket["count"] += 1
        bucket["sum"] += r.score

    type_stats = [
        {
            "question_type": key,
            "count": v["count"],
            "avg_score": round(v["sum"] / v["count"], 2),
            "max_score": v["max_score"],
            "avg_ratio": round(v["sum"] / v["count"] / v["max_score"], 3) if v["max_score"] else 0,
        }
        for key, v in by_type.items()
    ]

    return jsonify({
        "ok": True,
        "total": total,
        "avg_score": avg_score,
        "type_stats": type_stats,
        "records": [r.to_dict() for r in records],
    })


# ------------------------------------------------------------------ 弱项分析

@api.get("/weak-analysis")
@login_required
def weak_analysis():
    """分析用户各题型得分率，找到最弱项，自动推送该题型的一道新题。"""
    all_records = AnswerRecord.query.filter_by(user_id=g.user.id).all()
    if not all_records:
        q = random_question()
        return jsonify({
            "ok": True,
            "has_history": False,
            "message": "暂无作答记录，为你随机推送一道练习题。",
            "question": _format_question(q),
        })

    by_type = {}
    for r in all_records:
        key = r.question_type or "未分类"
        bucket = by_type.setdefault(key, {"count": 0, "sum": 0.0, "max_score": r.max_score})
        bucket["count"] += 1
        bucket["sum"] += r.score

    type_stats = sorted(
        [
            {
                "question_type": key,
                "count": v["count"],
                "avg_score": round(v["sum"] / v["count"], 2),
                "max_score": v["max_score"],
                "avg_ratio": round(v["sum"] / v["count"] / v["max_score"], 3) if v["max_score"] else 0,
            }
            for key, v in by_type.items()
        ],
        key=lambda x: x["avg_ratio"],
    )

    weakest = type_stats[0]
    weak_types = [t for t in type_stats if t["avg_ratio"] <= weakest["avg_ratio"] + 0.05]

    import random as _random
    picked_type = _random.choice(weak_types)["question_type"]

    recent_ids = [
        r.question_id for r in
        AnswerRecord.query.filter_by(user_id=g.user.id)
        .order_by(AnswerRecord.submitted_at.desc())
        .limit(10)
        .all()
    ]
    q = random_question(exclude_ids=recent_ids, question_type=picked_type)

    analysis_lines = ["📊 弱项分析报告\n"]
    for i, t in enumerate(type_stats):
        bar = "█" * max(1, int(t["avg_ratio"] * 20))
        marker = " 👈 最弱" if i == 0 else ""
        analysis_lines.append(
            f"{t['question_type']}：{t['avg_score']}/{t['max_score']}"
            f"（{int(t['avg_ratio']*100)}%）{bar}{marker}"
        )

    analysis_lines.append(
        f"\n🎯 你当前最薄弱的题型是【{picked_type}】，"
        f"以下是为你推送的专项练习："
    )

    return jsonify({
        "ok": True,
        "has_history": True,
        "analysis": "\n".join(analysis_lines),
        "type_stats": type_stats,
        "weakest_type": picked_type,
        "weakest_ratio": weakest["avg_ratio"],
        "question": _format_question(q),
    })


def _format_question(q: dict) -> dict:
    return {
        "id": q["id"],
        "type": q["type"],
        "title": q["title"],
        "material": q["material"],
        "prompt": q["prompt"],
        "max_score": q["max_score"],
        "word_limit": q["word_limit"],
    }


# ------------------------------------------------------------------ 热点话题

@api.get("/hot-topic")
def hot_topic():
    """随机返回一个申论热点话题卡片。"""
    topic = random_hot_topic()
    return jsonify({
        "ok": True,
        "topic": {
            "id": topic["id"],
            "title": topic["title"],
            "category": topic["category"],
            "background": topic["background"],
            "key_points": topic["key_points"],
            "essay_angle": topic["essay_angle"],
            "related_policies": topic["related_policies"],
        },
    })


# ------------------------------------------------------------------ 冲刺计划

@api.get("/sprint-plan")
def sprint_plan():
    """根据用户指定的距考试天数返回四阶段冲刺策略。支持 ?days=30 参数。"""
    try:
        days = int(request.args.get("days", 30))
    except ValueError:
        days = 30
    days = max(1, min(days, 365))
    plan = get_sprint_plan(days)
    return jsonify({"ok": True, "plan": plan})


# ------------------------------------------------------------------ 自由批改

def _parse_score_and_limit(text: str):
    """从题面自动识别分值与字数要求，识别不到则返回默认值。"""
    import re

    score = None
    m = re.search(r"[（(]\s*(\d{1,2})\s*分\s*[）)]", text)
    if not m:
        m = re.search(r"满分\s*(\d{1,2})\s*分", text)
    if not m:
        m = re.search(r"共\s*(\d{1,2})\s*分", text)
    if not m:
        m = re.search(r"(\d{1,2})\s*分", text)
    if m:
        val = int(m.group(1))
        if 5 <= val <= 100:
            score = float(val)

    word_limit = 0
    m = re.search(r"(?:不超过|不多于|不少于|不低于|控制在)\s*(\d{2,4})\s*字", text)
    if m:
        word_limit = int(m.group(1))
    else:
        m = re.search(r"(\d{2,4})\s*字(?:左右|以内|以上)?", text)
        if m:
            word_limit = int(m.group(1))

    return score, word_limit


@api.post("/free-grade")
@login_required
def free_grade():
    """接收用户粘贴的题目 + 答案，自动提取关键词并调用规则引擎批改。"""
    body = _json_body()
    question_text = (body.get("question") or "").strip()
    answer_text = (body.get("answer") or "").strip()

    if not question_text or not answer_text:
        return _fail("请同时提供题目内容和你的作答")

    import jieba.analyse
    keywords = jieba.analyse.extract_tags(question_text, topK=30)
    _STOP = {
        "材料", "给定", "资料", "结合", "谈谈", "简述", "概括", "分析", "指出",
        "说明", "归纳", "总结", "回答", "问题", "内容", "要求", "根据", "请",
        "分别", "谈谈", "谈谈你的看法", "看法", "理解", "认识", "评价", "对策",
        "建议", "原因", "意义", "作用", "影响", "表现", "特点", "请结合",
    }
    keywords = [k for k in keywords if k not in _STOP and len(k) >= 2][:15]
    if not keywords:
        keywords = jieba.analyse.extract_tags(question_text, topK=15)

    # 从题面识别真实分值与字数要求，避免统一按 20 分制误判
    parsed_score, parsed_limit = _parse_score_and_limit(question_text)

    fake_question = {
        "id": "free",
        "type": "自由批改",
        "title": question_text[:50] + ("..." if len(question_text) > 50 else ""),
        "material": question_text,
        "prompt": "请根据以上材料作答",
        "keywords": keywords,
        "max_score": parsed_score if parsed_score else 20,
        "word_limit": parsed_limit,
        "free_mode": True,
    }

    result = grade_answer(current_app, fake_question, answer_text)
    return jsonify({
        "ok": True,
        "score": result["score"],
        "max_score": result["max_score"],
        "grade": result.get("grade"),
        "comment": result.get("comment"),
        "engine": result.get("engine"),
        "detail": result.get("detail"),
    })


# ------------------------------------------------------------------ 知识库

@api.get("/knowledge/search")
def knowledge_search():
    """语义搜索知识库，输入关键词返回相关材料片段。支持 ?q=数字乡村&top_k=3。"""
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify({"ok": False, "error": "请提供搜索关键词（?q=xxx）"}), 400
    try:
        top_k = int(request.args.get("top_k", 5))
    except ValueError:
        top_k = 5
    top_k = max(1, min(top_k, 10))
    results, engine = search(query, top_k=top_k, with_engine=True)
    return jsonify({
        "ok": True,
        "query": query,
        "engine": engine,
        "total": len(results),
        "results": results,
    })


@api.get("/knowledge/stats")
def knowledge_stats():
    """知识库统计信息（内容量、分类、检索引擎状态等）。"""
    stats = get_stats()
    stats["retrieval"] = embedding.get_stats()
    return jsonify({"ok": True, "stats": stats})


@api.get("/knowledge/categories")
def knowledge_categories():
    """知识库分类列表。"""
    return jsonify({"ok": True, "categories": get_categories()})


# ------------------------------------------------------------------ 错误处理

@api.app_errorhandler(404)
def not_found(_err):
    return jsonify({"ok": False, "error": "接口不存在"}), 404


@api.app_errorhandler(405)
def method_not_allowed(_err):
    return jsonify({"ok": False, "error": "请求方法不被允许"}), 405


@api.app_errorhandler(500)
def server_error(err):
    logger.exception("服务端异常：%s", err)
    return jsonify({"ok": False, "error": "服务器内部错误"}), 500
