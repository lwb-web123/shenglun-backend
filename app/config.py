# -*- coding: utf-8 -*-
"""集中配置。所有敏感项走环境变量 / .env，不硬编码。"""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # dotenv 没装也能跑，直接读系统环境变量
    pass

BASE_DIR = Path(__file__).resolve().parent.parent
INSTANCE_DIR = BASE_DIR / "instance"
INSTANCE_DIR.mkdir(parents=True, exist_ok=True)


def _as_int(value: str, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-key")

    # SQLite 数据库文件：instance/shenglun.db
    SQLALCHEMY_DATABASE_URI = "sqlite:///" + str(INSTANCE_DIR / "shenglun.db")
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = {"pool_pre_ping": True}

    # 大模型（DeepSeek 兼容 OpenAI 协议）。API_KEY 为空则自动走规则引擎降级评分
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
    DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
    DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    LLM_TIMEOUT = _as_int(os.getenv("LLM_TIMEOUT", "60"), 60)
