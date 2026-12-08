# -*- coding: utf-8 -*-
"""SQLAlchemy 数据模型：User / AnswerRecord"""
from datetime import datetime, timezone

from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


def utcnow() -> datetime:
    """统一用 UTC 时间，避免本地时区导致排序错乱。"""
    return datetime.now(timezone.utc)


class User(db.Model):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at = db.Column(db.DateTime, default=utcnow, nullable=False)

    records = db.relationship(
        "AnswerRecord",
        backref="user",
        lazy=True,
        cascade="all, delete-orphan",
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "username": self.username,
            "created_at": self.created_at.strftime("%Y-%m-%d %H:%M:%S"),
        }


class AnswerRecord(db.Model):
    __tablename__ = "answer_records"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(
        db.Integer, db.ForeignKey("users.id"), nullable=False, index=True
    )
    question_id = db.Column(db.String(32), nullable=False)
    question_type = db.Column(db.String(32), nullable=True)
    question_title = db.Column(db.String(255), nullable=True)
    answer_text = db.Column(db.Text, nullable=False)
    score = db.Column(db.Float, nullable=False, default=0.0)
    max_score = db.Column(db.Float, nullable=False, default=15.0)
    grade = db.Column(db.String(16), nullable=True)        # 五档：一档~五档
    comment = db.Column(db.Text, nullable=True)             # 模型/规则引擎点评
    engine = db.Column(db.String(16), default="rule")       # llm | rule
    submitted_at = db.Column(db.DateTime, default=utcnow, nullable=False)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "question_id": self.question_id,
            "question_type": self.question_type,
            "question_title": self.question_title,
            "answer_text": self.answer_text,
            "score": self.score,
            "max_score": self.max_score,
            "grade": self.grade,
            "comment": self.comment,
            "engine": self.engine,
            "submitted_at": self.submitted_at.strftime("%Y-%m-%d %H:%M:%S"),
        }
