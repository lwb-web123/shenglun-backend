# -*- coding: utf-8 -*-
"""
简化版鉴权：
- 密码用 werkzeug 的 PBKDF2 哈希存库，不落明文
- 登录后签发带过期时间的签名 Token（itsdangerous，Flask 自带依赖，无需额外安装）
- 需要鉴权的接口通过 Authorization: Bearer <token> 传递

毕业设计够用；若要上生产，换成 flask-login + 服务端 Session 或 JWT 即可。
"""
import functools

from flask import current_app, g, jsonify, request
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from werkzeug.security import check_password_hash, generate_password_hash

from .models import User

TOKEN_MAX_AGE = 7 * 24 * 3600  # Token 有效期 7 天


def hash_password(raw: str) -> str:
    return generate_password_hash(raw)


def verify_password(raw: str, hashed: str) -> bool:
    return check_password_hash(hashed, raw)


def _serializer() -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(current_app.config["SECRET_KEY"], salt="shenglun-auth")


def create_token(user_id: int) -> str:
    return _serializer().dumps({"uid": user_id})


def parse_token(token: str):
    """返回 user_id；无效或过期返回 None。"""
    if not token:
        return None
    try:
        data = _serializer().loads(token, max_age=TOKEN_MAX_AGE)
    except (BadSignature, SignatureExpired):
        return None
    return data.get("uid") if isinstance(data, dict) else None


def _read_token() -> str:
    header = request.headers.get("Authorization", "")
    if header.startswith("Bearer "):
        return header[7:].strip()
    # 兼容演示场景：也允许放在请求体的 token 字段里
    body = request.get_json(silent=True)
    if isinstance(body, dict):
        return str(body.get("token") or "").strip()
    return ""


def login_required(view):
    """装饰器：校验 Token，把用户对象挂到 g.user。"""

    @functools.wraps(view)
    def wrapper(*args, **kwargs):
        user_id = parse_token(_read_token())
        user = User.query.get(user_id) if user_id else None
        if user is None:
            return jsonify({"ok": False, "error": "登录状态无效或已过期，请重新登录"}), 401
        g.user = user
        return view(*args, **kwargs)

    return wrapper


def current_user_optional():
    """不强制登录的场景：能识别就返回 User，否则 None。"""
    user_id = parse_token(_read_token())
    return User.query.get(user_id) if user_id else None
