# -*- coding: utf-8 -*-
"""申论知识库：纯 Python 自研 TF-IDF 检索引擎。

教师要求中的"接入材料知识库"即为此模块。
零外部依赖，纯 Python 实现 TF-IDF 分词、加权、余弦相似度检索。
适合毕业论文答辩——原理清晰、代码可控、每一步都解释得通。
"""
import json
import jieba 
import logging
import math
import os
from collections import defaultdict
from typing import Optional

logger = logging.getLogger(__name__)

_data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
_storage_file = os.path.join(_data_dir, "kb_documents.json")
_documents = []

_doc_tf = []
_idf = {}
_vocab = set()

_doc_vectors = None
_doc_vectors_key = None


def _tokenize(text: str) -> list:
    """中文分词：使用 jieba 精准切词 + 二元字组补充召回。"""
    text = ''.join(ch for ch in text if '\u4e00' <= ch <= '\u9fff')
    words = list(jieba.cut(text))
    tokens = [w for w in words if len(w) >= 2]
    chars = [ch for ch in text]
    for i in range(len(chars) - 1):
        tokens.append(chars[i] + chars[i + 1])
    return tokens


def _compute_tf(tokens: list) -> dict:
    """计算词频 TF（归一化）。"""
    tf = {}
    n = len(tokens) if tokens else 1
    for t in tokens:
        tf[t] = tf.get(t, 0) + 1
    for t in tf:
        tf[t] /= n
    return tf


def _rebuild_index():
    """重建全文索引：TF-IDF 矩阵 + 词表。"""
    global _doc_tf, _idf, _vocab, _doc_vectors, _doc_vectors_key
    _doc_vectors = None
    _doc_vectors_key = None
    _doc_tf = []
    _idf = {}
    _vocab = set()
    if not _documents:
        return

    doc_count = len(_documents)
    df = defaultdict(int)

    for doc in _documents:
        tokens = _tokenize(doc["content"])
        unique_tokens = set(tokens)
        tf = _compute_tf(tokens)
        _doc_tf.append(tf)
        _vocab.update(tf.keys())
        for t in unique_tokens:
            df[t] += 1

    for term in _vocab:
        _idf[term] = math.log((doc_count + 1) / (df.get(term, 0) + 1)) + 1


def _load_from_disk():
    global _documents
    if os.path.exists(_storage_file):
        try:
            with open(_storage_file, "r", encoding="utf-8") as f:
                _documents = json.load(f)
            if _documents:
                _rebuild_index()
                logger.info("从磁盘加载知识库: %d 篇文档", len(_documents))
                return True
        except (json.JSONDecodeError, OSError):
            _documents = []
    return False


def _save_to_disk():
    os.makedirs(_data_dir, exist_ok=True)
    with open(_storage_file, "w", encoding="utf-8") as f:
        json.dump(_documents, f, ensure_ascii=False, indent=2)
    logger.info("知识库已保存: %d 篇文档 -> %s", len(_documents), _storage_file)


def add_material(title: str, content: str, category: str = "通用", source: str = "") -> str:
    """向知识库中添加一份材料。"""
    import uuid
    doc_id = str(uuid.uuid4())[:8]

    _documents.append({
        "id": doc_id,
        "title": title,
        "content": content,
        "category": category,
        "source": source,
    })
    _rebuild_index()
    _save_to_disk()
    logger.info("知识库入库: [%s] %s (%d 字)", doc_id, title, len(content))
    return doc_id


def _cosine_sim(vec_a: dict, vec_b: dict) -> float:
    """计算两个 TF-IDF 向量的余弦相似度。"""
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for t in vec_a:
        if t in vec_b:
            dot += vec_a[t] * vec_b[t]
        norm_a += vec_a[t] ** 2
    for v in vec_b.values():
        norm_b += v ** 2
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def _ensure_doc_vectors():
    """惰性构建文档向量，失败返回 None（触发降级）。"""
    global _doc_vectors, _doc_vectors_key
    from . import embedding
    if not embedding.is_enabled() or not _documents:
        return None
    key = len(_documents)
    if _doc_vectors is not None and _doc_vectors_key == key:
        return _doc_vectors
    texts = [d.get("title", "") + "。" + d.get("content", "") for d in _documents]
    vecs = embedding.embed_texts(texts)
    if vecs is None:
        return None
    _doc_vectors = vecs
    _doc_vectors_key = key
    logger.info("文档向量已就绪: %d 篇 x %d 维", len(vecs), len(vecs[0]) if vecs else 0)
    return vecs


def _search_vector(query: str, top_k: int = 5, category: Optional[str] = None):
    """语义向量检索。不具备条件或调用失败时返回 None，交由 TF-IDF 兜底。"""
    from . import embedding
    doc_vecs = _ensure_doc_vectors()
    if doc_vecs is None:
        return None
    query_vecs = embedding.embed_texts([query])
    if not query_vecs:
        return None
    qv = query_vecs[0]

    scored = []
    for idx, dv in enumerate(doc_vecs):
        sim = embedding.cosine(qv, dv)
        if sim > 0:
            scored.append((idx, sim))
    scored.sort(key=lambda x: x[1], reverse=True)

    items = []
    for idx, sim in scored:
        doc = _documents[idx]
        if category and doc.get("category", "") != category:
            continue
        items.append({
            "content": doc["content"],
            "title": doc["title"],
            "category": doc.get("category", ""),
            "source": doc.get("source", ""),
            "score": round(sim, 4),
        })
        if len(items) >= top_k:
            break
    return items


def _search_tfidf(query: str, top_k: int = 5, category: Optional[str] = None) -> list:
    """TF-IDF 字面检索（原有实现，作为向量检索的兜底方案）。"""
    global _idf
    if not _documents:
        _load_from_disk()
    if not _documents:
        return []

    query_tokens = _tokenize(query)
    query_tf = _compute_tf(query_tokens)

    query_vec = {}
    for t, tf_val in query_tf.items():
        if t in _idf:
            query_vec[t] = tf_val * _idf[t]

    doc_vecs = []
    for tf in _doc_tf:
        vec = {}
        for t, tf_val in tf.items():
            if t in _idf:
                vec[t] = tf_val * _idf[t]
        doc_vecs.append(vec)

    scored = []
    for idx, dv in enumerate(doc_vecs):
        cos = _cosine_sim(query_vec, dv)
        doc = _documents[idx]
        text = doc.get("title", "") + doc.get("content", "")
        overlap = sum(1 for t in set(query_tokens) if len(t) >= 2 and t in text)
        kw_score = overlap / max(len(set(t for t in query_tokens if len(t) >= 2)), 1)
        final = cos * 0.7 + kw_score * 0.3
        if final > 0:
            scored.append((idx, final))
    scored.sort(key=lambda x: x[1], reverse=True)

    items = []
    for idx, score in scored:
        doc = _documents[idx]
        if category and doc.get("category", "") != category:
            continue
        items.append({
            "content": doc["content"],
            "title": doc["title"],
            "category": doc.get("category", ""),
            "source": doc.get("source", ""),
            "score": round(score, 4),
        })
        if len(items) >= top_k:
            break
    return items


def search(query: str, top_k: int = 5, category: Optional[str] = None, with_engine: bool = False):
    """统一检索入口：优先向量语义检索，不可用时自动降级 TF-IDF。"""
    items = _search_vector(query, top_k, category)
    if items is not None:
        return (items, "vector") if with_engine else items
    items = _search_tfidf(query, top_k, category)
    return (items, "tfidf") if with_engine else items


def get_categories() -> list:
    if not _documents:
        _load_from_disk()
    return sorted(set(d.get("category", "通用") for d in _documents))


def get_stats() -> dict:
    if not _documents:
        _load_from_disk()
    return {
        "total_documents": len(_documents),
        "categories": get_categories(),
        "db_path": _storage_file,
    }


_PRESET_MATERIALS = [
    {
        "title": "数字乡村建设与基层治理现代化",
        "category": "乡村振兴",
        "source": "《数字乡村发展战略纲要》",
        "content": (
            "数字乡村是乡村振兴的战略方向，也是建设数字中国的重要内容。"
            "要着力发挥信息化在推进乡村治理体系和治理能力现代化中的基础支撑作用，"
            "繁荣发展乡村网络文化，构建乡村数字治理新体系。"
            "加快推动政务服务一网通办向村一级延伸，提升村级综合服务信息化水平。"
            "同时要关注老年群体数字素养提升，避免因技术迭代造成新的数字鸿沟。"
            "推动线上线下服务融合，建立适应农村特点的数字服务模式。"
        ),
    },
    {
        "title": "新质生产力与高质量发展",
        "category": "经济发展",
        "source": "《2024年政府工作报告》",
        "content": (
            "加快发展新质生产力，以科技创新引领产业创新，"
            "推动传统产业高端化、智能化、绿色化转型。"
            "新质生产力的核心是科技创新，关键在于人才支撑和制度创新。"
            "要打通基础研究、技术攻关、成果转化、人才支撑的全链条，"
            "构建产学研用深度融合的创新体系。"
            "因地制宜发展新质生产力，不同地区应根据自身资源禀赋和产业基础，"
            "选择差异化的创新发展路径，避免一哄而上、同质化竞争。"
        ),
    },
    {
        "title": "基层减负与干部担当",
        "category": "政府治理",
        "source": "《关于解决形式主义突出问题为基层减负的通知》",
        "content": (
            "基层减负的要义是减去非必要的程序性负担，而非减去服务群众的责任担当。"
            "要厘清权责边界，建立科学的考核评价机制，让基层干部把精力用在解决实际问题上。"
            "减负不等于减责，减形式不等于减担当。"
            "应当建立容错纠错机制，激励干部敢于担当、积极作为。"
            "优化考核方式，不搞一刀切，注重实绩和群众满意度评价。"
        ),
    },
    {
        "title": "银发经济与养老服务体系建设",
        "category": "民生保障",
        "source": "《十四五国家老龄事业发展和养老服务体系规划》",
        "content": (
            "构建居家社区机构相协调、医养康养相结合的养老服务体系。"
            "大力发展银发经济，支持养老服务与医疗、健康、文化、旅游等产业融合发展。"
            "推动智慧养老技术应用，开发适老化智能产品和服务。"
            "加强养老服务人才培养，建立职业化和专业化的养老护理队伍。"
            "关注农村养老服务短板，推进县乡村三级养老服务网络建设。"
        ),
    },
    {
        "title": "生态文明建设与绿色转型",
        "category": "生态环保",
        "source": "《关于完整准确全面贯彻新发展理念做好碳达峰碳中和工作的意见》",
        "content": (
            "推动经济社会发展全面绿色转型，加快形成节约资源和保护环境的空间格局。"
            "深入实施垃圾分类制度，建立分类投放、分类收集、分类运输、分类处理的全程体系。"
            "倡导简约适度、绿色低碳的生活方式，开展绿色生活创建行动。"
            "建立碳普惠机制，鼓励公众参与减排行动。"
            "发展绿色金融，支持绿色技术创新和环保产业发展。"
            "坚持山水林田湖草沙一体化保护和系统治理。"
        ),
    },
    {
        "title": "优化营商环境与民营经济",
        "category": "经济发展",
        "source": "《优化营商环境条例》",
        "content": (
            "持续深化放管服改革，推行一件事一次办、一网通办、跨省通办。"
            "维护公平竞争的市场秩序，清理废除妨碍统一市场和公平竞争的各种规定。"
            "加大对中小微企业的扶持力度，缓解融资难融资贵问题。"
            "构建亲清政商关系，建立健全政企沟通机制。"
            "营造市场化、法治化、国际化的营商环境，激发各类经营主体活力。"
        ),
    },
    {
        "title": "青年就业与职业技能提升",
        "category": "民生保障",
        "source": "《关于推动现代职业教育高质量发展的意见》",
        "content": (
            "坚持就业优先政策，把促进青年特别是高校毕业生就业工作摆在更加突出的位置。"
            "推动职业教育与产业需求对接，深化产教融合、校企合作。"
            "加快构建终身职业技能培训体系，支持劳动者终身学习。"
            "完善灵活就业人员的社会保障制度，保障新就业形态劳动者合法权益。"
            "鼓励创业带动就业，营造有利于创新创业的良好环境。"
        ),
    },
    {
        "title": "城市更新与韧性城市建设",
        "category": "城市治理",
        "source": "《十四五新型城镇化实施方案》",
        "content": (
            "推进以人为核心的新型城镇化，实施城市更新行动。"
            "加快老旧小区改造，完善社区公共服务设施配套。"
            "建设海绵城市，增强防洪排涝能力，提升城市防灾减灾水平。"
            "建设智慧防灾预警系统，完善应急管理体系建设。"
            "鼓励居民参与社区共建共治，构建人人有责、人人尽责的社区治理共同体。"
            "在城乡建设中加强历史文化保护传承，保留城市记忆。"
        ),
    },
    {
        "title": "老旧小区改造的做法与经验",
        "category": "申论材料",
        "source": "S市调研报告",
        "content": (
            "老旧小区改造应坚持先征询后改造的原则，通过居民议事会、院坝会等形式收集意见，"
            "真正做到一小区一方案。资金筹措方面可设立市级改造专项资金，按改造面积给予补助，"
            "同时引导社会资本参与。改造内容应涵盖加装电梯、雨污管网分流、增设停车位、绿化提升等。"
            "改造完成后须建立长效管理机制，引入专业化物业服务，建立居民监督评价机制，确保改造成果不反弹。"
        ),
    },
    {
        "title": "数字政务建设的难点与对策",
        "category": "申论材料",
        "source": "A市调研报告",
        "content": (
            "数字政务建设中数据不互通是首要难题，不同部门系统间数据格式不一致导致信息孤岛。"
            "老年人数字鸿沟问题突出，需要提供适老化服务和人工辅助通道。"
            "基层重复填报现象严重，增加不必要的行政负担。"
            "线上线下审批流程衔接不畅，未能实现真正的不见面审批。"
            "平台运维力量不足，故障应急响应机制缺失。"
        ),
    },
]


def init_knowledge_base(force: bool = False):
    """初始化知识库，入库预设素材（已持久化则跳过）。"""
    global _documents, _doc_tf, _idf, _vocab
    if not _documents:
        _load_from_disk()
    if _documents and not force:
        logger.info("知识库已有 %d 条数据，跳过初始化", len(_documents))
        return len(_documents)
    if force:
        _documents = []
    total = 0
    for m in _PRESET_MATERIALS:
        add_material(m["title"], m["content"], m["category"], m["source"])
        total += 1
    logger.info("知识库初始化完成，已入库 %d 篇材料", total)
    return len(_documents)