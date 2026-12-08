# -*- coding: utf-8 -*-
"""应用工厂：初始化数据库、跨域、蓝图注册"""
import logging
import os

from flask import Flask, jsonify, send_from_directory

from .config import Config
from .models import db


def create_app(config_class=Config) -> Flask:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    app = Flask(__name__, instance_relative_config=False)
    app.config.from_object(config_class)
    # 保证 JSON 响应中文不被转义成 \uXXXX
    app.json.ensure_ascii = False

    db.init_app(app)

    # 跨域：毕业设计直接放开，前端 file:// 或任意端口都能访问
    from flask_cors import CORS
    CORS(app, resources={r"/api/*": {"origins": "*"}}, supports_credentials=False)

    from .routes import api
    app.register_blueprint(api)

    from .knowledge_base import init_knowledge_base

    @app.get("/")
    def index():
        frontend_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")
        return send_from_directory(frontend_dir, "申论备考管家-已对接.html")

    # 托管前端页面：访问 http://127.0.0.1:5000/demo 即可使用前后端交互效果
    frontend_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")

    @app.get("/demo")
    def demo_index():
        return send_from_directory(frontend_dir, "申论备考管家-已对接.html")

    @app.get("/demo/<path:filename>")
    def demo_files(filename):
        return send_from_directory(frontend_dir, filename)

    with app.app_context():
        db.create_all()
        init_knowledge_base()

    return app