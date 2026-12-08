# -*- coding: utf-8 -*-
"""启动入口。

本地开发：python run.py  ->  http://127.0.0.1:5000
云端部署：由平台注入 HOST/PORT/DEBUG 环境变量，gunicorn 直接引用 run:app
"""
import os

from app import create_app

app = create_app()

if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("DEBUG", "1").lower() in ("1", "true", "yes")
    app.run(host=host, port=port, debug=debug)