from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import OUTPUT_DIR, TOP_K
from .db import connect, init_db, reset_db
from .ingest import insert_case_with_conn
from .retrieval import _province_of, stats
from .text import normalize_space, split_tags


DEFAULT_COMPETITION_DIR = Path(__file__).resolve().parents[1] / "测试集" / "配套数据"
TRAIN_QUERIES_PATH = os.getenv("COMPETITION_TRAIN_QUERIES_PATH", "")
DEFAULT_SUBMISSION_PATH = OUTPUT_DIR / "retrieval_submission.jsonl"
DEFAULT_CASE_PROFILE_PATH = OUTPUT_DIR / "case_profiles" / "competition_case_profiles.jsonl"
DEFAULT_RERANKER_PATH = OUTPUT_DIR / "reranker" / "fact_reranker_v29_risk_blend_clean_top100.json"
_COMPETITION_INDEX: dict[str, Any] = {}
ENABLE_TRAIN_PROFILE_INDEX = os.getenv("COMPETITION_TRAIN_PROFILE_INDEX", "0") == "1"
ENABLE_LABELED_QUERY_MEMORY = os.getenv("COMPETITION_LABELED_QUERY_MEMORY", "0") == "1"
ENABLE_LABELED_RISK_PRIOR = os.getenv("COMPETITION_LABELED_RISK_PRIOR", "1") == "1"
ENABLE_LABELED_RISK_CLASSIFIER = os.getenv("COMPETITION_LABELED_RISK_CLASSIFIER", "1") != "0"
ENABLE_LABELED_RISK_OVERRIDE = os.getenv("COMPETITION_LABELED_RISK_OVERRIDE", "0") == "1"
ENABLE_LABELED_CASE_NEIGHBOR = os.getenv("COMPETITION_LABELED_CASE_NEIGHBOR", "1") != "0"
ENABLE_CASE_PROFILE_NEIGHBOR = os.getenv("COMPETITION_CASE_PROFILE_NEIGHBOR", "1") != "0"
ENABLE_EMBEDDING_RETRIEVAL = os.getenv("COMPETITION_EMBEDDING_RETRIEVAL", "1") != "0"
ENABLE_BM25_RETRIEVAL = os.getenv("COMPETITION_BM25_RETRIEVAL", "1") != "0"
ENABLE_FACT_SCENARIO_TEMPLATES = os.getenv("COMPETITION_FACT_SCENARIO_TEMPLATES", "0") == "1"
ENABLE_FACT_UNIT_INDEX = os.getenv("COMPETITION_FACT_UNIT_INDEX", "1") != "0"
ENABLE_CASE_QUERY_BRIDGE = os.getenv("COMPETITION_CASE_QUERY_BRIDGE", "0") == "1"
FACT_UNIT_MAX_PER_CASE = int(os.getenv("COMPETITION_FACT_UNIT_MAX_PER_CASE", "3"))
EMBEDDING_MODEL_NAME = os.getenv("COMPETITION_EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
REMOTE_EMBEDDING_URL = os.getenv("COMPETITION_REMOTE_EMBEDDING_URL", "http://127.0.0.1:11434/api/embed")
REMOTE_EMBEDDING_MODEL = os.getenv("COMPETITION_REMOTE_EMBEDDING_MODEL", "bge-m3:latest")
REMOTE_EMBEDDING_PROVIDER = os.getenv("COMPETITION_REMOTE_EMBEDDING_PROVIDER", "auto").strip().lower()
REMOTE_EMBEDDING_API_KEY = os.getenv("COMPETITION_REMOTE_EMBEDDING_API_KEY", "")
REMOTE_EMBEDDING_DIMENSIONS = int(os.getenv("COMPETITION_REMOTE_EMBEDDING_DIMENSIONS", "1024"))
REMOTE_EMBEDDING_QUERY_INSTRUCT = os.getenv("COMPETITION_REMOTE_EMBEDDING_QUERY_INSTRUCT", "")
REMOTE_EMBEDDING_STRICT = os.getenv("COMPETITION_REMOTE_EMBEDDING_STRICT", "0") == "1"
REMOTE_EMBEDDING_RETRIES = int(os.getenv("COMPETITION_REMOTE_EMBEDDING_RETRIES", "3"))
ENABLE_REMOTE_EMBEDDING = os.getenv("COMPETITION_REMOTE_EMBEDDING", "1") != "0" and bool(REMOTE_EMBEDDING_URL)
REMOTE_EMBEDDING_BATCH_SIZE = int(os.getenv("COMPETITION_REMOTE_EMBEDDING_BATCH_SIZE", "8"))
REMOTE_EMBEDDING_TIMEOUT = float(os.getenv("COMPETITION_REMOTE_EMBEDDING_TIMEOUT", "60"))
REMOTE_EMBEDDING_MAX_CHARS = int(os.getenv("COMPETITION_REMOTE_EMBEDDING_MAX_CHARS", "900"))
SCORE_TFIDF_WEIGHT = float(os.getenv("COMPETITION_SCORE_TFIDF_WEIGHT", "0.0"))
SCORE_EMBEDDING_WEIGHT = float(os.getenv("COMPETITION_SCORE_EMBEDDING_WEIGHT", "0.0"))
SCORE_BM25_WEIGHT = float(os.getenv("COMPETITION_SCORE_BM25_WEIGHT", "0.0"))
SCORE_PRIOR_MAX = float(os.getenv("COMPETITION_SCORE_PRIOR_MAX", "0.15"))
SCORE_TAG_BOOST_MAX = float(os.getenv("COMPETITION_SCORE_TAG_BOOST_MAX", "0.224"))
SCORE_TAG_BOOST_UNIT = float(os.getenv("COMPETITION_SCORE_TAG_BOOST_UNIT", "0.077"))
SCORE_FACET_MAX = float(os.getenv("COMPETITION_SCORE_FACET_MAX", "0.192"))
SCORE_FACET_UNIT = float(os.getenv("COMPETITION_SCORE_FACET_UNIT", "0.084"))
SCORE_FACET_BASE = float(os.getenv("COMPETITION_SCORE_FACET_BASE", "0.018"))
SCORE_FINGERPRINT_MAX = float(os.getenv("COMPETITION_SCORE_FINGERPRINT_MAX", "0.12"))
SCORE_FINGERPRINT_UNIT = float(os.getenv("COMPETITION_SCORE_FINGERPRINT_UNIT", "0.03"))
SCORE_TAG_SPRAWL_UNIT = float(os.getenv("COMPETITION_SCORE_TAG_SPRAWL_UNIT", "0.005"))
SCORE_TAG_SPRAWL_MAX = float(os.getenv("COMPETITION_SCORE_TAG_SPRAWL_MAX", "0.05"))
SCORE_TAG_SPRAWL_START = int(os.getenv("COMPETITION_SCORE_TAG_SPRAWL_START", "12"))
SCORE_EVIDENCE_DIVERSITY_MAX = float(os.getenv("COMPETITION_SCORE_EVIDENCE_DIVERSITY_MAX", "0.09"))
SCORE_EVIDENCE_DIVERSITY_UNIT = float(os.getenv("COMPETITION_SCORE_EVIDENCE_DIVERSITY_UNIT", "0.018"))
SCORE_SPECIFIC_EVIDENCE_MAX = float(os.getenv("COMPETITION_SCORE_SPECIFIC_EVIDENCE_MAX", "0.0"))
SCORE_SPECIFIC_EVIDENCE_UNIT = float(os.getenv("COMPETITION_SCORE_SPECIFIC_EVIDENCE_UNIT", "0.018"))
SCORE_EVIDENCE_ALIGNMENT_MAX = float(os.getenv("COMPETITION_SCORE_EVIDENCE_ALIGNMENT_MAX", "0.0"))
SCORE_PROFILE_COVERAGE_MAX = float(os.getenv("COMPETITION_SCORE_PROFILE_COVERAGE_MAX", "0.12"))
SCORE_PROFILE_COVERAGE_UNIT = float(os.getenv("COMPETITION_SCORE_PROFILE_COVERAGE_UNIT", "0.025"))
SCORE_CASE_QUALITY_MAX = float(os.getenv("COMPETITION_SCORE_CASE_QUALITY_MAX", "0.0"))
ENABLE_QUERY_EXPANSION_RETRIEVAL = os.getenv("COMPETITION_QUERY_EXPANSION_RETRIEVAL", "1") != "0"
SCORE_QUERY_EXPANSION_TFIDF_WEIGHT = float(os.getenv("COMPETITION_SCORE_QUERY_EXPANSION_TFIDF_WEIGHT", "0.02"))
SCORE_QUERY_EXPANSION_EMBEDDING_WEIGHT = float(os.getenv("COMPETITION_SCORE_QUERY_EXPANSION_EMBEDDING_WEIGHT", "0.02"))
SCORE_QUERY_EXPANSION_BM25_WEIGHT = float(os.getenv("COMPETITION_SCORE_QUERY_EXPANSION_BM25_WEIGHT", "0.12"))
RERANK_CANDIDATE_MULTIPLIER = int(os.getenv("COMPETITION_RERANK_CANDIDATE_MULTIPLIER", "4"))
RERANK_CANDIDATE_MIN = int(os.getenv("COMPETITION_RERANK_CANDIDATE_MIN", "100"))
SEARCH_TOP_K_MAX = int(os.getenv("COMPETITION_SEARCH_TOP_K_MAX", "100"))
TRAIN_EVAL_FOLDS = int(os.getenv("COMPETITION_TRAIN_EVAL_FOLDS", "5"))
TRAIN_VALIDATION_SPLIT_COUNT = int(os.getenv("COMPETITION_TRAIN_VALIDATION_SPLIT_COUNT", "180"))
SUPERVISION_DATASET = os.getenv("COMPETITION_SUPERVISION_DATASET", "train180")
SCORE_TRAIN_PROFILE_SOURCE_BOOST = float(os.getenv("COMPETITION_SCORE_TRAIN_PROFILE_SOURCE_BOOST", "0.25"))
SCORE_RISK_PROFILE_SOURCE_BOOST = float(os.getenv("COMPETITION_SCORE_RISK_PROFILE_SOURCE_BOOST", "0.08"))
SCORE_FACT_PROFILE_SOURCE_BOOST = float(os.getenv("COMPETITION_SCORE_FACT_PROFILE_SOURCE_BOOST", "0.0"))
SCORE_FACT_UNIT_SOURCE_BOOST = float(os.getenv("COMPETITION_SCORE_FACT_UNIT_SOURCE_BOOST", "0.005"))
SCORE_CASE_QUERY_BRIDGE_SOURCE_BOOST = float(os.getenv("COMPETITION_SCORE_CASE_QUERY_BRIDGE_SOURCE_BOOST", "0.012"))
SCORE_RAW_TEXT_SOURCE_BOOST = float(os.getenv("COMPETITION_SCORE_RAW_TEXT_SOURCE_BOOST", "0.04"))
SCORE_STRUCTURED_SOURCE_BOOST = float(os.getenv("COMPETITION_SCORE_STRUCTURED_SOURCE_BOOST", "0.02"))
SCORE_NEIGHBOR_MAX = float(os.getenv("COMPETITION_SCORE_NEIGHBOR_MAX", "3.8"))
SCORE_NEIGHBOR_TOP_RANK_BONUS = float(os.getenv("COMPETITION_SCORE_NEIGHBOR_TOP_RANK_BONUS", "0.05"))
NEIGHBOR_TOP_RANK_BONUS_CUTOFF = int(os.getenv("COMPETITION_NEIGHBOR_TOP_RANK_BONUS_CUTOFF", "3"))
ENABLE_LABELED_EMBEDDING_NEIGHBOR = os.getenv("COMPETITION_LABELED_EMBEDDING_NEIGHBOR", "1") != "0"
SCORE_NEIGHBOR_TEXT_WEIGHT = float(os.getenv("COMPETITION_SCORE_NEIGHBOR_TEXT_WEIGHT", "0.20"))
SCORE_NEIGHBOR_EMBEDDING_WEIGHT = float(os.getenv("COMPETITION_SCORE_NEIGHBOR_EMBEDDING_WEIGHT", "0.80"))
SCORE_CASE_PROFILE_NEIGHBOR_WEIGHT = float(os.getenv("COMPETITION_SCORE_CASE_PROFILE_NEIGHBOR_WEIGHT", "0.5"))
SCORE_CASE_PROFILE_NEIGHBOR_THRESHOLD = float(os.getenv("COMPETITION_SCORE_CASE_PROFILE_NEIGHBOR_THRESHOLD", "0.05"))
SCORE_CASE_PROFILE_TOP_RANK_BONUS = float(os.getenv("COMPETITION_SCORE_CASE_PROFILE_TOP_RANK_BONUS", "0.1"))
CASE_PROFILE_TOP_RANK_BONUS_CUTOFF = int(os.getenv("COMPETITION_CASE_PROFILE_TOP_RANK_BONUS_CUTOFF", "5"))
LABELED_RISK_NEIGHBOR_TOP_N = int(os.getenv("COMPETITION_LABELED_RISK_NEIGHBOR_TOP_N", "12"))
LABELED_CASE_NEIGHBOR_TOP_N = int(os.getenv("COMPETITION_LABELED_CASE_NEIGHBOR_TOP_N", "10"))
LABELED_CASE_NEIGHBOR_WIDE_TOP_N = int(os.getenv("COMPETITION_LABELED_CASE_NEIGHBOR_WIDE_TOP_N", "80"))
RISK_OUTPUT_MAX = int(os.getenv("COMPETITION_RISK_OUTPUT_MAX", "3"))
ENABLE_TRAINED_RERANKER = os.getenv("COMPETITION_TRAINED_RERANKER", "0") != "0"
TRAINED_RERANKER_PATH = Path(os.getenv("COMPETITION_TRAINED_RERANKER_PATH", str(DEFAULT_RERANKER_PATH))).expanduser()
TRAINED_RERANKER_BLEND = float(os.getenv("COMPETITION_TRAINED_RERANKER_BLEND", "1.0"))
TRAINED_RERANKER_BASE_ANCHOR = float(os.getenv("COMPETITION_TRAINED_RERANKER_BASE_ANCHOR", "0.0"))
VALIDATION_PRIOR_WEIGHT = float(os.getenv("COMPETITION_VALIDATION_PRIOR_WEIGHT", "4.0"))
USE_VALIDATION_LABELS_FOR_SUPERVISION = os.getenv("COMPETITION_USE_VALIDATION_LABELS", "0") == "1"
_EMBEDDING_MODEL: Any | None = None
_REMOTE_EMBEDDING_CACHE: dict[str, list[float]] | None = None
_TRAINED_RERANKER: dict[str, Any] | None | bool = None

GENERIC_EVIDENCE_TERMS = {
    "保险",
    "产品",
    "客户",
    "投保",
    "保单",
    "保障",
    "收益",
    "风险",
    "宣传",
    "销售",
    "公司",
    "银行",
    "监管",
    "违规",
    "违法",
}

DEFAULT_WIDE_NEIGHBOR_RISKS = ""
WIDE_NEIGHBOR_RISKS = {
    canonical_risk_name
    for canonical_risk_name in (
        part.strip()
        for part in os.getenv("COMPETITION_WIDE_NEIGHBOR_RISKS", DEFAULT_WIDE_NEIGHBOR_RISKS).split(",")
    )
    if canonical_risk_name
}

RAW_TEXT_SECTION_HINTS = [
    "主要违法",
    "违法违规事实",
    "违规事实",
    "经查",
    "查明",
    "销售",
    "宣传",
    "产品说明会",
    "培训",
    "话术",
    "保本",
    "保息",
    "收益",
    "利息",
    "赠送",
    "返佣",
    "回扣",
    "代签",
    "未如实",
    "未告知",
    "隐瞒",
    "欺骗",
    "误导",
    "处罚",
    "罚款",
]

FACT_PROFILE_HINTS = [
    "经查",
    "主要违法",
    "违法违规事实",
    "违规事实",
    "违法行为",
    "存在以下",
    "存在下列",
    "欺骗投保人",
    "销售误导",
    "误导性内容",
    "保险合同约定以外",
    "承诺给予",
    "回扣",
    "返现",
    "赠送",
    "宣传",
    "产品说明会",
    "产说会",
    "培训课件",
    "电话销售",
    "回访",
    "隐瞒",
    "证据",
    "违反",
    "行政处罚依据",
]

LOW_VALUE_FACT_HINTS = [
    "缴纳罚款",
    "逾期",
    "开户银行",
    "账户名称",
    "账号",
    "如不服",
    "行政复议",
    "提起诉讼",
    "手机扫一扫",
]

RISK_KEYWORDS = {
    "欺骗投保人": ["欺骗", "骗", "误导", "假称", "虚假", "不真实", "养老金", "养老社区", "专属福利", "政策补贴", "内部名额"],
    "销售误导": ["误导", "保本", "保息", "银行储蓄", "存款", "本金安全", "不会亏", "一定赔", "返本", "收益", "利息", "换个地方存钱", "返还保费", "全额返还", "储蓄型", "专属储蓄计划", "银行和保险", "合同写明", "白纸黑字"],
    "夸大收益": ["夸大收益", "高收益", "翻倍", "复利", "年化", "利息", "回报", "超过银行", "收益率", "撬动", "杠杆", "赚到", "结算利率", "分红实现率", "利滚利", "锁定利率"],
    "虚假宣传": ["虚假宣传", "不实宣传", "虚假", "不真实", "不存在", "编造", "让利", "不赚钱", "国家制度保障", "监管背书", "官方推荐", "财政兜底"],
    "合同外利益": ["合同外利益", "约定以外", "赠送", "补贴", "加油卡", "体检卡", "洗车券", "购物卡", "礼品", "礼券", "返现", "优惠", "优惠活动", "折扣", "打折", "预交", "预缴", "保养", "洗车", "服务券", "体检套餐", "电话医生", "专家门诊", "品牌电饭煲", "电饭煲", "蓝牙耳机", "保温杯", "茶具", "健康手册", "集分宝", "抵扣券", "代金券"],
    "赠送利益": ["赠送", "礼品", "体检卡", "加油卡", "洗车券", "服务券", "购物卡", "礼包", "抽奖", "保养", "洗车", "福利", "体检套餐", "VIP服务", "直播间下单送", "专属权益", "电饭煲", "蓝牙耳机", "保温杯", "茶具", "健康手册", "集分宝", "抵扣券", "代金券"],
    "回扣返佣": ["回扣", "返佣", "返还保费", "返现", "现金返还", "手续费返还", "折扣", "打折", "保费优惠", "预交", "预缴", "8.5折", "内部渠道", "返点", "优惠价", "首年保费", "返您", "返你", "微信转", "个人贴钱", "特殊渠道", "七五折", "7.5折", "贴费", "变相降费", "批退保费"],
    "产品说明会违规": ["产说会", "产品说明会", "说明会", "讲座", "沙龙", "现场推介", "发布会", "现场签单"],
    "培训材料违规": ["培训材料", "培训课件", "培训会", "培训会上", "产品培训会", "培训话术", "话术教材", "内部培训", "销售手册", "新人班", "展业册", "新人培训", "给新人培训", "讲师", "讲师讲", "各位同事", "各位老师", "基本话术", "产品亮点话术", "资料发到群", "客户问", "跟客户解释", "不要主动", "不要说保险", "低档", "中档红利"],
    "回访违规": ["回访", "电话回访", "未回访", "回访不实", "回访话术"],
    "电销违规": ["电销", "电话销售", "电话话术", "致电", "客服经理"],
    "不当比较": ["对比", "比较", "比其他", "比银行", "比理财", "更划算", "余额宝", "大额存单", "银行单利", "社保", "没法比", "同样保障", "报价", "比价"],
    "贬低竞品": ["贬低", "诋毁", "诋毁同业", "同业", "别家公司", "其他公司不好", "竞品", "小公司", "赔不起", "赔不出来", "不靠谱", "拒赔", "各种理由拒赔", "便宜没好货", "买亏", "根本没法比"],
    "绝对化表述": ["最好", "最安全", "唯一", "第一", "绝对", "肯定", "百分百", "稳赚", "一定"],
    "承诺收益": ["承诺收益", "保本保息", "保本", "保息", "固定收益", "保证收益", "本金安全", "利息马上", "白纸黑字", "锁定终身利率", "固定领取", "写进合同", "保底领取"],
    "保证收益": ["保证收益", "保本", "保息", "固定利息", "保证回报", "稳赚", "保底收益", "最低收益"],
    "弱化风险提示": ["不用担心", "风险很低", "没有风险", "免责不用担心", "一定会赔", "退保没损失", "忽略免责", "不用看条款", "保险保障基金兜底", "倒闭不用担心"],
    "隐瞒重要信息": ["隐瞒", "未告知", "未说明", "免责", "等待期", "退保损失", "费用扣除", "重要情况", "现金价值", "质押贷款", "保单贷款", "宽限期", "垫交", "犹豫期"],
    "虚构收益率": ["虚构收益率", "固定利息", "3%到20%", "70%", "日复利", "编造收益", "演示利率", "历史收益", "最高收益"],
    "诱导投保": ["诱导", "限时", "名额不多", "抓紧", "活动截止", "专属", "只限今天", "马上领取", "停售", "限额", "限量", "马上要", "赶紧", "最后一批", "即将下架"],
    "避债避税": ["避债", "避税", "资产隔离", "债务隔离", "税务筹划", "传承不纳税", "遗产税", "离婚分割", "夫妻共同财产", "保险金信托"],
    "虚列费用套取资金": ["虚列费用", "套取资金", "套取费用", "发票", "报销", "财务数据不真实"],
    "代理人管理不到位": ["代理人", "销售人员", "执业登记", "执业证", "管理不到位"],
    "委托无资质机构销售": ["无资质", "未取得资质", "委托销售", "第三方销售", "合作机构"],
    "未按规定使用费率条款": ["费率", "条款", "备案", "折扣", "保费计算", "未按规定"],
    "客户信息不真实": ["客户信息", "不真实", "代签", "代抄录", "联系方式虚假", "客户资料"],
}

KEYWORD_FALSE_POSITIVES = {
    "保本": ["投保本"],
    "保息": ["投保信息"],
    "收益": ["受益人", "受益权"],
    "保养": ["养老保险"],
}

RISK_EQUIVALENTS = {
    "误导": {"误导", "销售误导", "欺骗投保人", "虚假宣传"},
    "夸大宣传": {"夸大宣传", "虚假宣传", "夸大收益", "绝对化表述"},
    "赠送利益": {"合同外利益", "赠送利益", "回扣返佣"},
    "合同外利益": {"合同外利益", "赠送利益", "回扣返佣"},
    "回扣返佣": {"合同外利益", "赠送利益", "回扣返佣"},
    "承诺收益": {"承诺收益", "保证收益", "夸大收益", "销售误导"},
    "保证收益": {"承诺收益", "保证收益", "夸大收益", "销售误导"},
    "夸大收益": {"夸大收益", "虚构收益率", "承诺收益", "销售误导"},
    "虚构收益率": {"虚构收益率", "夸大收益", "承诺收益", "销售误导"},
    "弱化风险提示": {"弱化风险提示", "隐瞒重要信息", "销售误导"},
    "隐瞒重要信息": {"隐瞒重要信息", "弱化风险提示", "销售误导"},
    "虚假宣传": {"虚假宣传", "欺骗投保人", "销售误导"},
    "欺骗投保人": {"欺骗投保人", "虚假宣传", "销售误导"},
    "不当比较": {"不当比较", "贬低竞品", "销售误导", "夸大收益", "虚假宣传"},
    "贬低竞品": {"贬低竞品", "不当比较", "销售误导"},
}

RISK_ALIASES = {
    "误导": "销售误导",
    "夸大宣传": "虚假宣传",
    "销售欺骗": "欺骗投保人",
    "夸大服务": "虚假宣传",
}

RISK_PROFILE_EXPANSIONS = {
    "承诺收益": ["保本保息", "保证收益", "固定收益", "本金安全", "利息", "复利", "银行存款", "储蓄计划", "白纸黑字", "稳赚", "到期返还", "返本", "全额返还保费", "锁定利率", "保底领取", "写进合同"],
    "保证收益": ["保本保息", "固定收益", "保证回报", "本金安全", "稳赚", "存款", "利息", "最低收益", "保底收益"],
    "夸大收益": ["高收益", "收益翻倍", "复利滚存", "年化收益", "比银行高", "利息更高", "收益率", "分红很高", "结算利率", "分红实现率", "利滚利"],
    "销售误导": ["银行保险", "储蓄计划", "存款", "保险理财", "不用担心", "误导宣传", "不实说明", "客户经理销售", "专属储蓄", "银行联合推出"],
    "欺骗投保人": ["欺骗", "误导", "虚假说明", "不真实宣传", "隐瞒事实", "夸大收益", "错误解释保险责任"],
    "虚假宣传": ["不实宣传", "宣传资料不真实", "课件误导", "产品说明会", "虚构收益", "夸大产品"],
    "合同外利益": ["赠送礼品", "加油卡", "体检卡", "购物卡", "保费优惠", "折扣", "预交保费", "合同约定以外利益", "体检套餐", "电话医生", "VIP服务"],
    "赠送利益": ["赠送", "礼品", "礼包", "服务券", "体检卡", "加油卡", "抽奖", "客户活动", "直播福利", "专属权益", "电饭煲", "蓝牙耳机", "保温杯", "茶具", "健康手册", "集分宝", "抵扣券", "代金券"],
    "回扣返佣": ["返佣", "回扣", "返还保费", "现金返还", "保费打折", "手续费返还", "预缴优惠", "返点", "首年保费优惠", "微信转账", "内部优惠", "特殊渠道", "贴费", "变相降费"],
    "弱化风险提示": ["不用担心", "没有风险", "一定赔", "免责不用看", "退保没损失", "保障百分百", "倒闭不用担心", "保障基金兜底"],
    "隐瞒重要信息": ["隐瞒免责", "未告知等待期", "未提示退保损失", "费用扣除", "重要信息未说明", "回访不实", "现金价值", "保单贷款", "犹豫期"],
    "不当比较": ["比银行划算", "比理财高", "收益比较", "存款利息", "银行单利", "其他金融产品", "余额宝", "大额存单", "社保", "同业比较", "同样保障对比", "报价比较"],
    "贬低竞品": ["贬低或诋毁同业", "小公司赔不出来", "便宜没好货", "拒赔不靠谱", "其他公司产品没法比"],
    "绝对化表述": ["最好", "唯一", "第一", "百分百", "绝对安全", "一定", "肯定", "市场最优"],
    "诱导投保": ["限时", "名额有限", "抓紧购买", "活动截止", "专属福利", "现在不买就没有"],
    "电销违规": ["电话销售", "电销话术", "客服经理", "电话回访", "录音", "致电客户"],
    "产品说明会违规": ["产品说明会", "产说会", "讲师现场", "课件", "现场讲解", "沙龙"],
    "培训材料违规": ["培训课件", "培训资料", "话术教材", "销售手册", "内部培训"],
    "回访违规": ["回访", "电话回访", "回访不实", "阻碍回访", "代接回访电话", "更改电话号码"],
    "避债避税": ["避债", "避税", "资产隔离", "财富传承", "债务隔离", "税务筹划", "遗产税", "离婚分割", "保险金信托"],
}

FACET_KEYWORDS = {
    "返本返还": ["返本", "返还保费", "全额返还", "到期返还", "所交保费", "一分钱没花", "换个地方存钱"],
    "银行储蓄渠道": ["银行", "存款", "储蓄", "理财经理", "客户经理", "活期", "定期", "银保", "我行"],
    "分红万能收益": ["分红", "万能", "复利", "年化", "利息", "收益率", "日复利", "滚存", "保底", "结算利率", "分红实现率"],
    "车险服务利益": ["车险", "续保", "商业险", "4S店", "洗车", "保养", "出险", "理赔", "修车"],
    "礼品赠送": ["赠送", "礼品", "礼包", "购物卡", "加油卡", "体检卡", "洗车券", "服务券", "福利", "体检套餐", "电话医生", "直播福利", "电饭煲", "蓝牙耳机", "保温杯", "茶具", "健康手册", "集分宝", "抵扣券", "代金券"],
    "产品说明会": ["产品说明会", "产说会", "说明会", "讲师", "发布会", "宣讲", "现场签单"],
    "培训课件": ["培训", "课件", "新人班", "展业册", "宣传材料", "话术", "销售手册", "新人培训", "各位同事", "各位老师", "基本话术", "产品亮点话术", "资料发到群"],
    "电话电销": ["电话", "致电", "客服", "电销", "回访", "录音"],
    "停售限额": ["停售", "限额", "限量", "名额", "马上", "抓紧", "截止", "专属"],
    "少儿教育": ["少儿", "孩子", "教育", "上大学", "成长", "培训金", "教育金"],
    "养老年金": ["养老", "退休", "养老金", "年金", "养老社区", "每个月", "终身领取"],
    "健康重疾医疗": ["重疾", "医疗险", "大病", "癌症", "报销", "质子重离子", "保障", "确诊即赔"],
    "责任免责风险": ["免责", "等待期", "退保", "犹豫期", "费用扣除", "责任免除", "风险提示", "现金价值", "保单贷款"],
    "公司实力背书": ["偿付能力", "行业排名", "央企", "财政部", "国家", "龙头", "保障基金", "安全", "监管背书"],
    "避债避税传承": ["避债", "避税", "资产隔离", "债务隔离", "传承", "财富传承", "遗产税", "离婚分割", "保险金信托"],
    "医疗服务直付": ["直付", "专家门诊", "私立医院", "VIP病房", "绿通", "质子重离子"],
    "利率锁定领取": ["锁定利率", "固定领取", "保底领取", "写进合同", "终身领取"],
    "现金价值贷款": ["现金价值", "保单贷款", "质押贷款", "垫交", "宽限期"],
    "直播营销福利": ["直播", "直播间", "下单送", "主播", "专属福利"],
}

FINGERPRINT_KEYWORDS = {
    "产品:银行储蓄": ["银行", "存款", "定期", "活期", "储蓄", "理财经理", "客户经理", "我行", "银保", "银行代理", "专属储蓄"],
    "产品:分红年金": ["分红", "年金", "养老金", "万能账户", "生存金", "复利", "滚存", "终身领取", "每个月"],
    "产品:重疾医疗": ["重疾", "医疗险", "百万医疗", "住院", "进口药", "自费药", "确诊即赔", "质子重离子", "私人医生"],
    "产品:车险服务": ["车险", "商业险", "续保", "4S店", "出险", "修车", "保养", "洗车", "加油卡"],
    "产品:少儿教育": ["少儿", "孩子", "教育金", "成长计划", "上大学", "培训金"],
    "渠道:产品说明会": ["产品说明会", "产说会", "说明会", "现场签单", "现场讲解", "讲师", "沙龙"],
    "渠道:培训材料": ["培训", "课件", "新人班", "展业册", "销售手册", "话术教材", "宣讲使用", "新人培训", "各位同事", "各位老师", "基本话术", "产品亮点话术", "不要说保险", "资料发到群"],
    "渠道:电话回访": ["电话", "电销", "致电", "客服", "回访", "录音", "激活", "电话销售"],
    "渠道:直播线上": ["直播", "直播间", "主播", "下单", "粉丝", "线上活动", "微信公众号", "网络平台"],
    "动作:返本返还": ["返本", "返还保费", "全额返还", "到期返还", "交完就返本", "一分钱没花", "所交保费"],
    "动作:收益承诺": ["保本", "保息", "固定收益", "保证收益", "本金安全", "利息", "保底", "锁定利率", "写进合同"],
    "动作:收益演示": ["收益率", "年化", "单利", "复利", "分红实现率", "结算利率", "利益演示", "高档红利", "中档"],
    "动作:礼品赠送": ["赠送", "礼品", "礼包", "体检卡", "体检套餐", "购物卡", "电饭煲", "抽奖", "平板电脑", "空气净化器", "蓝牙耳机", "保温杯", "茶具", "健康手册", "集分宝", "抵扣券", "代金券"],
    "动作:车险返利": ["返现", "返佣", "回扣", "保费折扣", "保费优惠", "九折", "8.5折", "微信转账", "商业险保费", "七五折", "7.5折", "返您", "返你", "个人贴钱", "特殊渠道", "贴费", "变相降费", "批退保费"],
    "动作:重要信息隐瞒": ["免责", "等待期", "免赔期", "责任免除", "退保损失", "费用扣除", "完整告知", "风险提示"],
    "动作:保单贷款": ["保单贷款", "贷款利息", "现金价值", "质押贷款", "垫交", "宽限期"],
    "动作:不当比较": ["比银行", "比理财", "比存款", "余额宝", "大额存单", "其他公司", "竞品", "没法比", "小公司", "赔不出来", "拒赔", "便宜没好货", "买亏", "诋毁同业"],
    "动作:绝对化": ["最好", "唯一", "第一", "百分百", "绝对", "肯定", "最长", "最广", "最安全"],
    "动作:限时诱导": ["限时", "名额", "抓紧", "截止", "马上", "最后一批", "即将下架", "专属福利", "内部渠道"],
    "动作:避债避税": ["避债", "避税", "资产隔离", "债务隔离", "财富传承", "遗产税", "离婚分割", "保险金信托"],
    "动作:公司背书": ["国家", "政策", "财政部", "央企", "偿付能力", "行业龙头", "保障基金", "监管背书"],
}

FINGERPRINT_WEIGHTS = {
    "产品:银行储蓄": 1.2,
    "产品:重疾医疗": 1.2,
    "产品:车险服务": 1.25,
    "渠道:产品说明会": 1.15,
    "渠道:培训材料": 1.15,
    "渠道:电话回访": 1.15,
    "渠道:直播线上": 1.15,
    "动作:返本返还": 1.25,
    "动作:车险返利": 1.25,
    "动作:保单贷款": 1.25,
    "动作:避债避税": 1.25,
}

QUERY_RISK_EXPANSIONS = {
    "销售误导": ["将保险混同为存款、理财、储蓄计划", "未如实说明保险产品属性", "欺骗或误导投保人"],
    "欺骗投保人": ["虚假说明保险责任、收益或服务", "以不真实信息诱导客户投保", "隐瞒与保险合同有关的重要情况"],
    "虚假宣传": ["宣传资料不真实不准确", "对产品利益、服务范围或公司实力作不实宣传", "营销宣传内容与条款不一致"],
    "承诺收益": ["承诺保证收益或固定收益", "暗示本金安全、保本保息", "以历史收益或演示收益承诺未来收益"],
    "保证收益": ["承诺保证收益或保底收益", "将非保证利益表述为确定利益", "以合同写明为由暗示收益确定"],
    "夸大收益": ["片面展示收益率或利益演示", "夸大分红、万能账户、年金领取利益", "未提示收益不确定性"],
    "合同外利益": ["给予保险合同约定以外利益", "以礼品、服务、折扣、返现诱导投保", "变相给予投保人利益"],
    "赠送利益": ["赠送礼品、体检、购物卡、加油卡等利益", "以客户活动福利诱导购买保险", "保险销售附加合同外利益"],
    "回扣返佣": ["返还保险费或手续费", "给予保险费折扣、返佣、返点", "变相降低保费招揽客户"],
    "弱化风险提示": ["未充分提示免责条款、等待期、退保损失", "淡化保险责任限制和赔付条件", "暗示一定赔付或没有风险"],
    "隐瞒重要信息": ["隐瞒责任免除、费用扣除、现金价值、退保损失", "未向投保人说明合同重要内容", "片面宣传功能未说明限制条件"],
    "不当比较": ["与银行存款、理财、基金、社保或竞品片面比较", "贬低其他金融产品或保险产品", "使用不公平比较诱导购买"],
    "绝对化表述": ["使用最好、唯一、百分百、绝对安全等绝对化用语", "作出无法验证的极限化宣传", "夸大产品地位或保障范围"],
    "诱导投保": ["以停售、限时、名额、政策变化制造紧迫感", "利用恐吓、情感压力或利益诱导投保", "催促客户非理性购买"],
    "电销违规": ["电话销售身份说明不清", "电话销售录音和风险提示不完整", "以客服、银行等身份误导客户"],
    "产品说明会违规": ["产品说明会现场虚假宣传或诱导签单", "说明会课件夸大收益或服务", "利用讲师、嘉宾背书误导客户"],
    "培训材料违规": ["培训课件、话术手册存在误导内容", "内部培训指导销售人员不实宣传", "展业材料未客观说明产品风险"],
    "回访违规": ["阻碍或诱导客户回访", "提前告知回访答案", "回访记录与真实销售过程不一致"],
    "避债避税": ["宣传保险避债、避税、资产隔离、财富传承", "夸大保险金信托或受益人安排功能", "以规避债务或税务为卖点"],
}

QUERY_FINGERPRINT_EXPANSIONS = {
    "产品:银行储蓄": ["银行保险销售误导", "将保险产品包装为银行存款或储蓄计划"],
    "产品:分红年金": ["分红年金收益演示不确定", "以分红、万能账户、年金领取承诺收益"],
    "产品:重疾医疗": ["重疾医疗责任说明不完整", "夸大医疗服务、报销范围或赔付条件"],
    "产品:车险服务": ["车险返利、赠送服务或合同外利益", "以洗车保养加油卡等利益招揽续保"],
    "渠道:产品说明会": ["产品说明会虚假宣传", "现场讲解课件误导客户"],
    "渠道:培训材料": ["培训材料和销售话术误导", "内部课件宣传资料违规"],
    "渠道:电话回访": ["电话销售或回访违规", "电销身份说明和录音留痕问题"],
    "渠道:直播线上": ["线上直播营销赠送利益或夸大宣传", "网络平台保险销售误导"],
    "动作:返本返还": ["承诺返本返还保费", "将保险利益表述为到期返还或不花钱"],
    "动作:收益承诺": ["保本保息、固定收益、锁定利率", "承诺保证收益"],
    "动作:收益演示": ["利益演示片面展示", "以历史结算利率或分红实现率暗示未来收益"],
    "动作:礼品赠送": ["给予合同外礼品或服务", "赠送利益诱导投保", "赠送电饭煲、耳机、保温杯、抵扣券等合同外利益"],
    "动作:车险返利": ["保险费回扣返佣", "返现返点招揽车险客户", "以微信转账、贴费、特殊渠道折扣变相降费"],
    "动作:重要信息隐瞒": ["隐瞒免责、等待期、退保损失或费用扣除", "未充分提示保险合同重要信息"],
    "动作:保单贷款": ["片面宣传保单贷款功能", "未说明贷款利息、现金价值和保单失效风险"],
    "动作:不当比较": ["与银行、理财、社保、竞品不当比较", "片面比较诱导投保", "贬低同业、小公司、拒赔或不靠谱"],
    "动作:绝对化": ["绝对化宣传用语", "百分百、唯一、最好等极限表述"],
    "动作:限时诱导": ["停售限时名额诱导", "制造紧迫感催促投保"],
    "动作:避债避税": ["宣传避债避税资产隔离", "财富传承功能夸大"],
    "动作:公司背书": ["利用国家、央企、监管、偿付能力背书弱化风险", "夸大公司实力或安全性"],
}

SUGGESTION_TEMPLATES = {
    "合同外利益": "删除赠品、补贴、折扣、返现等合同外利益诱导表述，确保营销利益与保险合同及监管要求一致。",
    "赠送利益": "删除礼品、服务券、体检卡、加油卡等赠送诱导内容，改为客观说明产品保障责任和费用。",
    "回扣返佣": "停止以保费折扣、返佣、返现等方式招揽客户，完善销售费用和活动审批留痕。",
    "承诺收益": "删除保本保息、固定收益、保证回报等承诺性表述，改为展示利益演示假设和不确定性提示。",
    "保证收益": "删除保证收益或稳赚表述，补充收益不确定、费用扣除和退保损失提示。",
    "夸大收益": "删除夸大或片面展示收益率的文案，补充演示口径、风险提示和历史收益不代表未来的说明。",
    "弱化风险提示": "补充免责条款、等待期、退保损失、赔付条件等关键风险提示，不得暗示一定赔付。",
    "隐瞒重要信息": "在宣传材料显著位置披露合同重要信息，补充客户确认和销售过程留痕。",
    "绝对化表述": "删除最好、唯一、百分百、稳赚等绝对化表达，改用可验证、客观、中性的产品描述。",
    "电销违规": "规范电话销售开场身份、产品说明、风险提示和录音留痕，不得使用误导性话术。",
}


def data_paths(data_dir: str | Path = DEFAULT_COMPETITION_DIR) -> dict[str, Path]:
    root = Path(data_dir).expanduser()
    if not root.is_absolute():
        root = Path.cwd() / root
    train_path = Path(TRAIN_QUERIES_PATH).expanduser() if TRAIN_QUERIES_PATH else root / "retrieval_train_queries.jsonl"
    if not train_path.is_absolute():
        train_path = root / train_path
    return {
        "root": root,
        "cases": root / "gold_extraction_cases.jsonl",
        "train": train_path,
        "test": root / "test_questions.jsonl",
        "test_alt": root / "test_queries.jsonl",
        "labels": root / "test_gold_labels.jsonl",
        "risk_dict": root / "risk_type_dictionary.csv",
    }


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def load_risk_dictionary(data_dir: str | Path = DEFAULT_COMPETITION_DIR) -> list[dict]:
    path = data_paths(data_dir)["risk_dict"]
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def load_competition_cases(data_dir: str | Path = DEFAULT_COMPETITION_DIR) -> list[dict]:
    return read_jsonl(data_paths(data_dir)["cases"])


def competition_raw_text_dir(data_dir: str | Path = DEFAULT_COMPETITION_DIR) -> Path:
    return data_paths(data_dir)["root"].parent / "raw_text"


def read_case_raw_text(file_id: str, data_dir: str | Path = DEFAULT_COMPETITION_DIR) -> str:
    file_id = normalize_space(file_id)
    if not file_id:
        return ""
    path = competition_raw_text_dir(data_dir) / f"{file_id}.txt"
    if not path.exists():
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def compact_raw_text(text: str, max_lines: int = 80, max_chars: int = 12000) -> str:
    lines = []
    seen = set()
    for raw_line in text.splitlines():
        line = normalize_space(raw_line)
        if len(line) < 8:
            continue
        if line in seen:
            continue
        seen.add(line)
        if any(hint in line for hint in RAW_TEXT_SECTION_HINTS):
            lines.append(line)
        elif any(keyword_hit(line, kw) for keywords in RISK_KEYWORDS.values() for kw in keywords):
            lines.append(line)
        if len(lines) >= max_lines:
            break
    if not lines:
        lines = [normalize_space(line) for line in text.splitlines() if len(normalize_space(line)) >= 12][:max_lines]
    return "\n".join(lines)[:max_chars]


def split_index_chunks(text: str, size: int = 900, overlap: int = 140, limit: int = 10) -> list[str]:
    text = normalize_space(text)
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text) and len(chunks) < limit:
        end = min(len(text), start + size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def load_training_case_profiles(data_dir: str | Path = DEFAULT_COMPETITION_DIR) -> dict[str, list[dict]]:
    profiles: dict[str, list[dict]] = defaultdict(list)
    _, supervision_queries = evaluation_queries(data_dir, SUPERVISION_DATASET)
    for query in supervision_queries:
        query_text = normalize_space(query.get("query_text", ""))
        expected_risk = normalize_space(query.get("expected_risk_type", ""))
        if not query_text:
            continue
        for relevant in query.get("relevant_cases", []) or []:
            case_id = normalize_space(relevant.get("case_id", ""))
            if not case_id:
                continue
            profiles[case_id].append(
                {
                    "query_id": query.get("query_id", ""),
                    "query_text": query_text,
                    "expected_risk": expected_risk,
                    "relevance": relevant.get("relevance", ""),
                    "reason": normalize_space(relevant.get("reason", "")),
                }
            )
    for case_id, items in list(profiles.items()):
        profiles[case_id] = sorted(items, key=lambda item: relevance_weight(item.get("relevance", "")), reverse=True)[:12]
    return profiles


def competition_overview(data_dir: str | Path = DEFAULT_COMPETITION_DIR) -> dict:
    paths = data_paths(data_dir)
    risk_dict = load_risk_dictionary(paths["root"])
    latest_eval = read_latest_json(OUTPUT_DIR / "competition_evaluation_latest.json")
    latest_submission = DEFAULT_SUBMISSION_PATH
    imported = stats()
    raw_pdf_count = len(list((paths["root"].parents[0] / "raw_pdfs").glob("*.pdf"))) if (paths["root"].parents[0] / "raw_pdfs").exists() else 0
    return {
        "data_dir": str(paths["root"]),
        "files": {
            "gold_cases": count_jsonl(paths["cases"]),
            "train_queries": count_jsonl(paths["train"]),
            "test_questions": count_jsonl(paths["test"]),
            "test_labels": count_jsonl(paths["labels"]),
            "risk_types": len(risk_dict),
            "raw_pdfs": raw_pdf_count,
        },
        "imported": imported,
        "latest_evaluation": latest_eval,
        "latest_submission": {
            "path": str(latest_submission),
            "exists": latest_submission.exists(),
            "lines": count_jsonl(latest_submission),
        },
    }


def read_latest_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def import_competition_data(data_dir: str | Path = DEFAULT_COMPETITION_DIR, reset: bool = True) -> dict:
    paths = data_paths(data_dir)
    if not paths["cases"].exists():
        raise FileNotFoundError(f"未找到金选案例文件: {paths['cases']}")
    if reset:
        reset_db()
    init_db()
    cases = read_jsonl(paths["cases"])
    imported_cases = 0
    imported_chunks = 0
    errors: list[str] = []
    with connect() as conn:
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA temp_store = MEMORY")
        conn.execute("PRAGMA cache_size = -200000")
        conn.execute("BEGIN")
        try:
            for raw in cases:
                try:
                    record = competition_case_to_record(raw)
                    _, chunk_count = insert_case_with_conn(conn, record)
                    imported_cases += 1
                    imported_chunks += chunk_count
                except Exception as exc:
                    errors.append(f"{raw.get('case_id', '-')}: {exc}")
            conn.execute(
                "INSERT INTO import_runs(source_path, imported_cases, imported_chunks) VALUES (?, ?, ?)",
                (str(paths["cases"]), imported_cases, imported_chunks),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        conn.execute("PRAGMA optimize")
    clear_competition_index()
    return {
        "data_dir": str(paths["root"]),
        "imported_cases": imported_cases,
        "imported_chunks": imported_chunks,
        "risk_types": len(load_risk_dictionary(paths["root"])),
        "train_queries": count_jsonl(paths["train"]),
        "test_questions": count_jsonl(paths["test"]),
        "errors": errors[:20],
        "error_count": len(errors),
    }


def clear_competition_index() -> None:
    _COMPETITION_INDEX.clear()


def case_profile_cache_path() -> Path:
    return DEFAULT_CASE_PROFILE_PATH


def build_case_profile(case: dict, data_dir: str | Path = DEFAULT_COMPETITION_DIR) -> dict:
    raw_text = read_case_raw_text(case.get("file_id", ""), data_dir)
    structured = competition_case_to_record(case).get("content", "")
    base_text = "\n".join(part for part in [structured, raw_text] if normalize_space(part))
    fact_lines = extract_fact_lines(base_text, limit=14)
    evidence_lines = extract_fact_lines(base_text, limit=4, required_hints=["证据", "事实确认书", "调查笔录", "录音"])
    law_lines = extract_fact_lines(base_text, limit=4, required_hints=["违反", "行政处罚依据", "依据"])
    fact_context = "\n".join(
        part
        for part in [
            normalize_space(case.get("violation_behavior", "")),
            normalize_space(case.get("case_summary", "")),
            *fact_lines,
            *evidence_lines,
        ]
        if normalize_space(part)
    )
    risks = augment_case_risk_tags(normalize_case_risk_tags(case), fact_context)
    facets = extract_facets(fact_context)
    fingerprints = extract_fingerprints(fact_context)
    trigger_words = []
    for risk in risks:
        trigger_words.extend([keyword for keyword in RISK_KEYWORDS.get(risk, []) if keyword_hit(fact_context, keyword)])
    for fingerprint in fingerprints:
        trigger_words.extend([keyword for keyword in FINGERPRINT_KEYWORDS.get(fingerprint, []) if keyword_hit(fact_context, keyword)])
    return {
        "case_id": normalize_space(case.get("case_id", "")),
        "file_id": normalize_space(case.get("file_id", "")),
        "party_name": normalize_space(case.get("party_name", "")),
        "institution_type": normalize_space(case.get("institution_type", "")),
        "regulator": normalize_space(case.get("regulator", "")),
        "penalty_doc_no": normalize_space(case.get("penalty_doc_no", "")),
        "risks": risks,
        "raw_risk_tags": normalize_case_risk_tags(case),
        "facets": facets,
        "fingerprints": fingerprints,
        "trigger_words": list(dict.fromkeys(trigger_words))[:100],
        "fact_lines": fact_lines,
        "evidence_lines": evidence_lines,
        "law_lines": law_lines,
        "violation_behavior": normalize_space(case.get("violation_behavior", "")),
        "case_summary": normalize_space(case.get("case_summary", "")),
        "penalty_content": normalize_space(case.get("penalty_content", "")),
    }


def generate_case_profiles(
    data_dir: str | Path = DEFAULT_COMPETITION_DIR,
    output_path: str | Path = DEFAULT_CASE_PROFILE_PATH,
) -> dict:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    cases = load_competition_cases(data_dir)
    with output.open("w", encoding="utf-8") as fh:
        for case in cases:
            profile = build_case_profile(case, data_dir)
            fh.write(json.dumps(profile, ensure_ascii=False) + "\n")
    return {"path": str(output), "count": len(cases)}


def load_case_profile_cache(path: str | Path = DEFAULT_CASE_PROFILE_PATH) -> dict[str, dict]:
    cache_path = Path(path)
    if not cache_path.exists():
        return {}
    profiles: dict[str, dict] = {}
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            item = json.loads(line)
            case_id = normalize_space(item.get("case_id", ""))
            if case_id:
                profiles[case_id] = item
    return profiles


def competition_case_to_record(raw: dict) -> dict:
    risk_tags = raw.get("risk_tags") or []
    if isinstance(risk_tags, str):
        risk_tags = split_tags(risk_tags)
    tag_text = "、".join(str(tag) for tag in risk_tags if str(tag).strip())
    content_parts = [
        f"案例编号：{raw.get('case_id', '')}",
        f"原始文件：{raw.get('file_id', '')}",
        f"机构类型：{raw.get('institution_type', '')}",
        f"被处罚主体：{raw.get('party_name', '')}",
        f"处罚文书号：{raw.get('penalty_doc_no', '')}",
        f"风险标签：{tag_text}",
        f"违规行为：{raw.get('violation_behavior', '')}",
        f"处罚内容：{raw.get('penalty_content', '')}",
        f"案例摘要：{raw.get('case_summary', '')}",
        f"营销相关性：{raw.get('marketing_relevance_score', '')}；{raw.get('marketing_relevance_reason', '')}",
    ]
    main_tag = risk_tags[0] if risk_tags else "其他"
    return {
        "external_id": normalize_space(raw.get("case_id")),
        "title": normalize_space(f"{raw.get('case_id', '')}｜{main_tag}｜{raw.get('party_name', '')}")[:160],
        "decision_no": normalize_space(raw.get("penalty_doc_no")),
        "organization": normalize_space(raw.get("party_name")),
        "regulator": normalize_space(raw.get("regulator")),
        "region": "",
        "decision_date": "",
        "violation_type": tag_text or "其他",
        "tags": tag_text or "其他",
        "penalty_amount": None,
        "penalty_action": normalize_space(raw.get("penalty_content")),
        "law_basis": normalize_space(raw.get("penalty_doc_no")),
        "content": "\n".join(part for part in content_parts if normalize_space(part)),
        "related_case_ids": "",
        "source_file": normalize_space(raw.get("file_id")),
    }


def infer_competition_risks(text: str, data_dir: str | Path = DEFAULT_COMPETITION_DIR, limit: int = 4) -> list[dict]:
    text = normalize_space(text)
    risk_dict = load_risk_dictionary(data_dir)
    known = {row["risk_tag"]: row for row in risk_dict if row.get("risk_tag")}
    scores: dict[str, dict] = {}

    for tag, keywords in RISK_KEYWORDS.items():
        hits = [kw for kw in keywords if keyword_hit(text, kw)]
        if hits:
            canonical = canonical_risk(tag)
            current = scores.get(canonical)
            score = min(1.0, 0.42 + 0.12 * len(hits))
            item = {
                "risk_type": canonical,
                "score": min(1.0, 0.42 + 0.12 * len(hits)),
                "trigger_words": hits[:8],
                "category": known.get(canonical, known.get(tag, {})).get("category", ""),
            }
            if current is None or score > current.get("score", 0):
                scores[canonical] = item

    for tag, row in known.items():
        hits = [part for part in [tag, row.get("category", ""), *split_description(row.get("description", ""))] if part and part in text]
        canonical = canonical_risk(tag)
        if hits and canonical not in scores:
            scores[canonical] = {
                "risk_type": canonical,
                "score": 0.48,
                "trigger_words": hits[:6],
                "category": row.get("category", ""),
            }

    if not scores and any(word in text for word in ["保险", "产品", "客户", "投保", "保单"]):
        scores["销售误导"] = {"risk_type": "销售误导", "score": 0.28, "trigger_words": [], "category": "销售误导"}

    return sorted(scores.values(), key=lambda item: item["score"], reverse=True)[:limit]


def split_description(text: str) -> list[str]:
    text = normalize_space(text)
    for ch in "，。、；;或和的以":
        text = text.replace(ch, " ")
    return [part for part in text.split(" ") if len(part) >= 3]


def keyword_hit(text: str, keyword: str) -> bool:
    if not keyword or keyword not in text:
        return False
    false_fragments = KEYWORD_FALSE_POSITIVES.get(keyword, [])
    if not false_fragments:
        return True
    start = 0
    while True:
        idx = text.find(keyword, start)
        if idx < 0:
            return False
        left = max(0, idx - 3)
        right = min(len(text), idx + len(keyword) + 3)
        window = text[left:right]
        if not any(fragment in window for fragment in false_fragments):
            return True
        start = idx + 1


def expanded_risks(risks: list[str]) -> set[str]:
    result: set[str] = set()
    for risk in risks:
        risk = canonical_risk(risk)
        result.add(risk)
        result.update(RISK_EQUIVALENTS.get(risk, set()))
    return result


def canonical_risk(risk: str) -> str:
    risk = normalize_space(risk)
    return RISK_ALIASES.get(risk, risk)


def extract_facets(text: str) -> list[str]:
    text = normalize_space(text)
    if not text:
        return []
    facets = []
    for facet, keywords in FACET_KEYWORDS.items():
        if any(keyword_hit(text, keyword) for keyword in keywords):
            facets.append(facet)
    return facets


def facet_overlap_score(query_facets: list[str], case_facets: list[str]) -> float:
    if not query_facets or not case_facets:
        return 0.0
    overlap = set(query_facets) & set(case_facets)
    if not overlap:
        return 0.0
    return round(min(SCORE_FACET_MAX, SCORE_FACET_UNIT * len(overlap) + SCORE_FACET_BASE * min(len(query_facets), len(case_facets))), 4)


def extract_fingerprints(text: str) -> list[str]:
    text = normalize_space(text)
    if not text:
        return []
    fingerprints = []
    for fingerprint, keywords in FINGERPRINT_KEYWORDS.items():
        hits = [keyword for keyword in keywords if keyword_hit(text, keyword)]
        if hits:
            fingerprints.append(fingerprint)
    return fingerprints


def fingerprint_overlap_score(query_fingerprints: list[str], case_fingerprints: list[str]) -> float:
    if not query_fingerprints or not case_fingerprints:
        return 0.0
    overlap = set(query_fingerprints) & set(case_fingerprints)
    if not overlap:
        return 0.0
    weighted = sum(FINGERPRINT_WEIGHTS.get(item, 1.0) for item in overlap)
    breadth = min(len(query_fingerprints), len(case_fingerprints))
    return round(min(SCORE_FINGERPRINT_MAX, SCORE_FINGERPRINT_UNIT * weighted + 0.02 * breadth), 4)


def tag_sprawl_penalty(case_tags: set[str]) -> float:
    if len(case_tags) <= SCORE_TAG_SPRAWL_START or SCORE_TAG_SPRAWL_UNIT <= 0:
        return 0.0
    return round(min(SCORE_TAG_SPRAWL_MAX, (len(case_tags) - SCORE_TAG_SPRAWL_START) * SCORE_TAG_SPRAWL_UNIT), 4)


def evidence_diversity_boost(evidence: list[dict]) -> float:
    if len(evidence) <= 1 or SCORE_EVIDENCE_DIVERSITY_MAX <= 0:
        return 0.0
    top_score = float(evidence[0].get("score", 0.0) or 0.0)
    unique_sources = {normalize_space(evidence[0].get("source_type", ""))}
    support = 0.0
    for item in evidence[1:5]:
        source = normalize_space(item.get("source_type", ""))
        if source:
            unique_sources.add(source)
        score = float(item.get("score", 0.0) or 0.0)
        if top_score > 0 and score >= top_score * 0.72:
            support += SCORE_EVIDENCE_DIVERSITY_UNIT
    source_support = max(0, len(unique_sources) - 1) * SCORE_EVIDENCE_DIVERSITY_UNIT
    return round(min(SCORE_EVIDENCE_DIVERSITY_MAX, support + source_support), 4)


def specific_evidence_boost(query_text: str, evidence: list[dict]) -> float:
    if SCORE_SPECIFIC_EVIDENCE_MAX <= 0 or not evidence:
        return 0.0
    terms = specific_query_terms(query_text)
    if not terms:
        return 0.0
    score = 0.0
    seen_terms = set()
    for item in evidence[:5]:
        source = normalize_space(item.get("source_type", ""))
        if source not in {"raw_text", "fact_unit", "fact_profile"}:
            continue
        text = normalize_space(item.get("text", ""))
        if not text:
            continue
        source_weight = 1.35 if source == "fact_unit" else 1.0
        for term in terms:
            if term in seen_terms:
                continue
            if keyword_hit(text, term):
                seen_terms.add(term)
                score += SCORE_SPECIFIC_EVIDENCE_UNIT * source_weight * specific_term_weight(term)
    return round(min(SCORE_SPECIFIC_EVIDENCE_MAX, score), 4)


def specific_query_terms(query_text: str) -> list[str]:
    text = normalize_space(query_text)
    terms = []
    for keyword_groups in [FACET_KEYWORDS, FINGERPRINT_KEYWORDS, RISK_KEYWORDS]:
        for keywords in keyword_groups.values():
            for keyword in keywords:
                keyword = normalize_space(keyword)
                if len(keyword) < 2 or keyword in GENERIC_EVIDENCE_TERMS:
                    continue
                if keyword_hit(text, keyword):
                    terms.append(keyword)
    for pattern in [
        r"\d+(?:\.\d+)?%",
        r"\d+(?:\.\d+)?折",
        r"[一二三四五六七八九十]+折",
        r"\d+(?:\.\d+)?万",
        r"\d+(?:\.\d+)?元",
        r"\d+(?:\.\d+)?年",
        r"\d+(?:\.\d+)?种",
    ]:
        terms.extend(match.group(0) for match in re.finditer(pattern, text))
    for part in split_description(text):
        if len(part) >= 4 and part not in GENERIC_EVIDENCE_TERMS:
            terms.append(part)
    return list(dict.fromkeys(terms))[:40]


def specific_term_weight(term: str) -> float:
    if re.search(r"\d", term):
        return 1.25
    if len(term) >= 5:
        return 1.15
    return 1.0


def evidence_alignment_score(query_text: str, match: dict) -> float:
    if SCORE_EVIDENCE_ALIGNMENT_MAX <= 0:
        return 0.0
    terms = specific_query_terms(query_text)
    if not terms:
        return 0.0
    evidence_text = normalize_space(
        " ".join(
            normalize_space(item.get("text", ""))
            for item in (match.get("evidence", []) or [])[:5]
            if normalize_space(item.get("text", ""))
        )
    )
    if not evidence_text:
        return 0.0
    total_weight = 0.0
    matched_weight = 0.0
    for term in terms:
        if term in GENERIC_EVIDENCE_TERMS:
            continue
        weight = specific_term_weight(term)
        total_weight += weight
        if keyword_hit(evidence_text, term):
            matched_weight += weight
    if total_weight <= 0 or matched_weight <= 0:
        return 0.0
    coverage = matched_weight / total_weight
    density = min(1.0, matched_weight / 6.0)
    return round(SCORE_EVIDENCE_ALIGNMENT_MAX * (0.68 * coverage + 0.32 * density), 6)


def apply_evidence_alignment_rerank(matches: list[dict], query_text: str) -> list[dict]:
    if SCORE_EVIDENCE_ALIGNMENT_MAX <= 0 or len(matches) <= 1:
        return matches
    reranked = []
    for item in matches:
        alignment = evidence_alignment_score(query_text, item)
        base_rank_score = float(item.get("trained_reranker_score", item.get("score", 0.0)) or 0.0)
        updated = dict(item)
        updated["evidence_alignment_score"] = alignment
        updated["final_reranker_score"] = round(base_rank_score + alignment, 6)
        reranked.append(updated)
    return sorted(reranked, key=lambda item: item.get("final_reranker_score", item.get("trained_reranker_score", item.get("score", 0.0))), reverse=True)


def profile_coverage_boost(query_fingerprints: list[str], query_facets: list[str], profile: dict | None) -> float:
    if not profile or SCORE_PROFILE_COVERAGE_MAX <= 0:
        return 0.0
    profile_fingerprints = set(profile.get("fingerprints", []) or [])
    profile_facets = set(profile.get("facets", []) or [])
    fp_overlap = set(query_fingerprints) & profile_fingerprints
    facet_overlap = set(query_facets) & profile_facets
    if not fp_overlap and not facet_overlap:
        return 0.0
    weighted = len(fp_overlap) * SCORE_PROFILE_COVERAGE_UNIT + len(facet_overlap) * SCORE_PROFILE_COVERAGE_UNIT * 0.55
    return round(min(SCORE_PROFILE_COVERAGE_MAX, weighted), 4)


RERANKER_BASE_FEATURE_NAMES = [
    "score",
    "score_norm",
    "reciprocal_rank",
    "base_score",
    "embedding_score",
    "bm25_score",
    "query_expansion_score",
    "query_expansion_bm25_score",
    "tag_boost",
    "phrase_boost",
    "facet_boost",
    "fingerprint_boost",
    "source_boost",
    "evidence_diversity_boost",
    "profile_coverage_boost",
    "matched_facets_count",
    "matched_fingerprints_count",
    "matched_risk_tags_count",
    "fact_unit_evidence_count",
    "raw_text_evidence_count",
    "risk_profile_evidence_count",
    "fact_profile_evidence_count",
]
RERANKER_FACET_FEATURE_NAMES = [f"facet:{name}" for name in FACET_KEYWORDS]
RERANKER_FINGERPRINT_FEATURE_NAMES = [f"fingerprint:{name}" for name in FINGERPRINT_KEYWORDS]
RERANKER_RISK_FEATURE_NAMES = [f"risk:{name}" for name in RISK_KEYWORDS]
RERANKER_FEATURE_NAMES = [
    *RERANKER_BASE_FEATURE_NAMES,
    *RERANKER_FACET_FEATURE_NAMES,
    *RERANKER_FINGERPRINT_FEATURE_NAMES,
    *RERANKER_RISK_FEATURE_NAMES,
]


def load_trained_reranker() -> dict[str, Any] | None:
    global _TRAINED_RERANKER
    if _TRAINED_RERANKER is not None:
        return None if _TRAINED_RERANKER is False else _TRAINED_RERANKER
    if not ENABLE_TRAINED_RERANKER or not TRAINED_RERANKER_PATH.exists():
        _TRAINED_RERANKER = False
        return None
    try:
        model = json.loads(TRAINED_RERANKER_PATH.read_text(encoding="utf-8"))
    except Exception:
        _TRAINED_RERANKER = False
        return None
    if model.get("model_type") == "sklearn_nonlinear":
        if model.get("feature_names") != RERANKER_FEATURE_NAMES or not model.get("model_path"):
            _TRAINED_RERANKER = False
            return None
        model_path = Path(str(model.get("model_path", ""))).expanduser()
        if not model_path.is_absolute():
            model_path = Path(__file__).resolve().parents[1] / model_path
        try:
            model["sklearn_model"] = joblib.load(model_path)
        except Exception:
            _TRAINED_RERANKER = False
            return None
        _TRAINED_RERANKER = model
        return model
    required = {"feature_names", "mean", "scale", "coef", "intercept"}
    if not required <= set(model):
        _TRAINED_RERANKER = False
        return None
    if model.get("feature_names") != RERANKER_FEATURE_NAMES:
        _TRAINED_RERANKER = False
        return None
    _TRAINED_RERANKER = model
    return model


def reranker_features(match: dict, rank: int, min_score: float, max_score: float) -> list[float]:
    evidence = match.get("evidence", []) or []
    source_counts = Counter(normalize_space(item.get("source_type", "")) for item in evidence)
    score = float(match.get("score", 0.0) or 0.0)
    score_norm = (score - min_score) / max(max_score - min_score, 1e-9)
    matched_facets = set(match.get("matched_facets", []) or [])
    matched_fingerprints = set(match.get("matched_fingerprints", []) or [])
    matched_risks = {canonical_risk(item) for item in (match.get("matched_risk_tags", []) or [])}
    values = [
        score,
        score_norm,
        1.0 / max(rank, 1),
        float(match.get("base_score", 0.0) or 0.0),
        float(match.get("embedding_score", 0.0) or 0.0),
        float(match.get("bm25_score", 0.0) or 0.0),
        float(match.get("query_expansion_score", 0.0) or 0.0),
        float(match.get("query_expansion_bm25_score", 0.0) or 0.0),
        float(match.get("tag_boost", 0.0) or 0.0),
        float(match.get("phrase_boost", 0.0) or 0.0),
        float(match.get("facet_boost", 0.0) or 0.0),
        float(match.get("fingerprint_boost", 0.0) or 0.0),
        float(match.get("source_boost", 0.0) or 0.0),
        float(match.get("evidence_diversity_boost", 0.0) or 0.0),
        float(match.get("profile_coverage_boost", 0.0) or 0.0),
        float(len(match.get("matched_facets", []) or [])),
        float(len(match.get("matched_fingerprints", []) or [])),
        float(len(match.get("matched_risk_tags", []) or [])),
        float(source_counts.get("fact_unit", 0)),
        float(source_counts.get("raw_text", 0)),
        float(source_counts.get("risk_profile", 0)),
        float(source_counts.get("fact_profile", 0)),
    ]
    values.extend(1.0 if name in matched_facets else 0.0 for name in FACET_KEYWORDS)
    values.extend(1.0 if name in matched_fingerprints else 0.0 for name in FINGERPRINT_KEYWORDS)
    values.extend(1.0 if name in matched_risks else 0.0 for name in RISK_KEYWORDS)
    return values


def apply_trained_reranker(matches: list[dict]) -> list[dict]:
    model = load_trained_reranker()
    if not model or len(matches) <= 1:
        return matches
    base_sorted = sorted(matches, key=lambda item: item["score"], reverse=True)
    scores = [float(item.get("score", 0.0) or 0.0) for item in base_sorted]
    min_score = min(scores)
    max_score = max(scores)
    if model.get("model_type") == "sklearn_nonlinear":
        sklearn_model = model.get("sklearn_model")
        if sklearn_model is None:
            return matches
        feature_rows = [reranker_features(item, rank, min_score, max_score) for rank, item in enumerate(base_sorted, start=1)]
        try:
            if hasattr(sklearn_model, "predict_proba"):
                model_scores = [float(value) for value in sklearn_model.predict_proba(feature_rows)[:, 1]]
            else:
                model_scores = [float(value) for value in sklearn_model.decision_function(feature_rows)]
        except Exception:
            return matches
        reranked = []
        for item, model_score in zip(base_sorted, model_scores):
            updated = dict(item)
            updated["trained_reranker_score"] = round(model_score, 6)
            updated["trained_reranker_probability"] = round(model_score, 6)
            updated["trained_reranker_model"] = str(model.get("sklearn_model_type", "sklearn"))
            reranked.append(updated)
        return sorted(reranked, key=lambda item: item.get("trained_reranker_score", item.get("score", 0.0)), reverse=True)
    mean = [float(value) for value in model.get("mean", [])]
    scale = [float(value) if float(value) != 0 else 1.0 for value in model.get("scale", [])]
    coef = [float(value) for value in model.get("coef", [])]
    intercept = float(model.get("intercept", 0.0))
    if model.get("model_type") == "risk_blend_pointwise_pairwise":
        point_coef = [float(value) for value in model.get("pointwise_coef", [])]
        pair_coef = [float(value) for value in model.get("pairwise_coef", [])]
        point_intercept = float(model.get("pointwise_intercept", 0.0))
        pair_intercept = float(model.get("pairwise_intercept", 0.0))
        if not (len(point_coef) == len(pair_coef) == len(RERANKER_FEATURE_NAMES)):
            return matches
        rows = []
        point_scores = []
        pair_scores = []
        for rank, item in enumerate(base_sorted, start=1):
            features = reranker_features(item, rank, min_score, max_score)
            point_logit = point_intercept + sum(value * weight for value, weight in zip(features, point_coef))
            point_probability = 1.0 / (1.0 + pow(2.718281828459045, -max(-50.0, min(50.0, point_logit))))
            pair_score = pair_intercept + sum(value * weight for value, weight in zip(features, pair_coef))
            rows.append((item, point_probability, pair_score))
            point_scores.append(point_probability)
            pair_scores.append(pair_score)
        point_min, point_max = min(point_scores), max(point_scores)
        pair_min, pair_max = min(pair_scores), max(pair_scores)
        risk_blends = {str(key): float(value) for key, value in (model.get("risk_blends") or {}).items()}
        default_blend = float(model.get("default_blend", TRAINED_RERANKER_BLEND))
        reranked = []
        for item, point_score, pair_score in rows:
            query_risks = item.get("query_risk_names", []) or []
            blends = [risk_blends[risk] for risk in query_risks if risk in risk_blends]
            blend = max(blends) if blends else default_blend
            point_norm = (point_score - point_min) / max(point_max - point_min, 1e-9)
            pair_norm = (pair_score - pair_min) / max(pair_max - pair_min, 1e-9)
            model_score = (1.0 - blend) * point_norm + blend * pair_norm
            base_norm = (float(item.get("score", 0.0) or 0.0) - min_score) / max(max_score - min_score, 1e-9)
            anchor = max(0.0, min(1.0, TRAINED_RERANKER_BASE_ANCHOR))
            trained_score = (1.0 - anchor) * model_score + anchor * base_norm
            updated = dict(item)
            updated["trained_reranker_score"] = round(trained_score, 6)
            updated["trained_reranker_probability"] = round(point_score, 6)
            updated["trained_reranker_blend"] = round(blend, 3)
            updated["trained_reranker_base_anchor"] = round(anchor, 3)
            reranked.append(updated)
        return sorted(reranked, key=lambda item: item.get("trained_reranker_score", item.get("score", 0.0)), reverse=True)
    if not (len(mean) == len(scale) == len(coef) == len(RERANKER_FEATURE_NAMES)):
        return matches
    reranked = []
    for rank, item in enumerate(base_sorted, start=1):
        features = reranker_features(item, rank, min_score, max_score)
        logit = intercept + sum(((value - avg) / std) * weight for value, avg, std, weight in zip(features, mean, scale, coef))
        probability = 1.0 / (1.0 + pow(2.718281828459045, -max(-50.0, min(50.0, logit))))
        base_norm = (float(item.get("score", 0.0) or 0.0) - min_score) / max(max_score - min_score, 1e-9)
        trained_score = (1.0 - TRAINED_RERANKER_BLEND) * base_norm + TRAINED_RERANKER_BLEND * probability
        updated = dict(item)
        updated["trained_reranker_score"] = round(trained_score, 6)
        updated["trained_reranker_probability"] = round(probability, 6)
        reranked.append(updated)
    return sorted(reranked, key=lambda item: item.get("trained_reranker_score", item.get("score", 0.0)), reverse=True)


def competition_search(
    query_text: str,
    top_k: int = TOP_K,
    data_dir: str | Path = DEFAULT_COMPETITION_DIR,
    prior_scope: str = "mixed",
    supervised_features: bool = True,
    exclude_query_id: str = "",
    exclude_case_ids: set[str] | None = None,
    exclude_supervision_query_ids: set[str] | None = None,
) -> dict:
    paths = data_paths(data_dir)
    top_k = max(1, min(top_k, max(20, SEARCH_TOP_K_MAX)))
    excluded_cases = {normalize_space(case_id) for case_id in (exclude_case_ids or set()) if normalize_space(case_id)}
    excluded_supervision = excluded_query_ids_set(exclude_query_id, exclude_supervision_query_ids)
    index = get_competition_index(paths["root"])
    risk_override = (
        labeled_risk_override_candidates(
            query_text,
            index,
            prior_scope=prior_scope,
            exclude_query_id=exclude_query_id,
            exclude_query_ids=excluded_supervision,
        )
        if supervised_features
        else []
    )
    risks = risk_override or merge_risk_candidates(
        infer_competition_risks(query_text, data_dir=data_dir),
        labeled_risk_candidates(
            query_text,
            index,
            prior_scope=prior_scope,
            exclude_query_id=exclude_query_id,
            exclude_query_ids=excluded_supervision,
        )
        if supervised_features
        else [],
    )
    risk_names = [item["risk_type"] for item in risks]
    risk_set = expanded_risks(risk_names)
    if not index["rows"]:
        return {
            "query_text": query_text,
            "risk_types": risk_names or ["其他"],
            "risk_candidates": risks,
            "matches": [],
            "suggestion": build_suggestion(risk_names),
            "route_trace": [],
            "embedding_provider": index.get("embedding_provider", "none"),
            "embedding_dimensions": 0,
        }
    supervised = (
        labeled_query_hit(query_text, index, exclude_query_id=exclude_query_id, exclude_query_ids=excluded_supervision)
        if supervised_features
        else None
    )
    if supervised and ENABLE_LABELED_QUERY_MEMORY:
        supervised_risks = parse_expected_risks(supervised.get("expected_risk_type", ""))
        if supervised_risks:
            risk_names = sorted(supervised_risks)
    query_terms = query_tokens(query_text)
    query_facets = extract_facets(query_text)
    query_fingerprints = extract_fingerprints(query_text)
    query_expansion_text = build_query_expansion_text(query_text, risk_names, query_facets, query_fingerprints)
    if index["matrix"] is None:
        vector_scores = []
        expanded_vector_scores = []
    else:
        query_vec = index["vectorizer"].transform([query_text])
        vector_scores = cosine_similarity(query_vec, index["matrix"]).flatten()
        expanded_vector_scores = (
            cosine_similarity(index["vectorizer"].transform([query_expansion_text]), index["matrix"]).flatten()
            if query_expansion_score_enabled(query_expansion_text, "tfidf")
            else []
        )
    embedding_scores = embedding_similarity_scores(query_text, index)
    expanded_embedding_scores = (
        embedding_similarity_scores(query_expansion_text, index)
        if query_expansion_score_enabled(query_expansion_text, "embedding")
        else []
    )
    bm25_scores = bm25_similarity_scores(query_text, index)
    expanded_bm25_scores = (
        bm25_similarity_scores(query_expansion_text, index) if query_expansion_score_enabled(query_expansion_text, "bm25") else []
    )
    case_scores: dict[str, dict] = {}
    neighbor_scores = (
        labeled_case_neighbor_scores(
            query_text,
            index,
            risk_names=risk_names,
            prior_scope=prior_scope,
            exclude_query_id=exclude_query_id,
            exclude_query_ids=excluded_supervision,
            exclude_case_ids=excluded_cases,
        )
        if supervised_features
        else {}
    )
    case_profile_scores = case_profile_neighbor_scores(query_text, index) if supervised_features else {}
    prior_scores = (
        labeled_risk_prior_scores(
            risk_names,
            index,
            prior_scope=prior_scope,
            exclude_query_id=exclude_query_id,
            exclude_query_ids=excluded_supervision,
            exclude_case_ids=excluded_cases,
        )
        if supervised_features
        else {}
    )
    for idx, row in enumerate(index["rows"]):
        if exclude_query_id and normalize_space(row.get("training_query_id", "")) == normalize_space(exclude_query_id):
            continue
        if row.get("source_type") == "train_profile" and normalize_space(row.get("external_id", "")) in excluded_cases:
            continue
        case_tags = set(split_tags(row["tags"])) | set(split_tags(row["violation_type"]))
        overlap = case_tags & risk_set
        base_score = float(vector_scores[idx]) if len(vector_scores) else 0.0
        embedding_score = float(embedding_scores[idx]) if len(embedding_scores) else 0.0
        bm25_score = float(bm25_scores[idx]) if len(bm25_scores) else 0.0
        expanded_base_score = float(expanded_vector_scores[idx]) if len(expanded_vector_scores) else 0.0
        expanded_embedding_score = float(expanded_embedding_scores[idx]) if len(expanded_embedding_scores) else 0.0
        expanded_bm25_score = float(expanded_bm25_scores[idx]) if len(expanded_bm25_scores) else 0.0
        query_expansion_score = (
            SCORE_QUERY_EXPANSION_TFIDF_WEIGHT * expanded_base_score
            + SCORE_QUERY_EXPANSION_EMBEDDING_WEIGHT * expanded_embedding_score
            + SCORE_QUERY_EXPANSION_BM25_WEIGHT * expanded_bm25_score
        )
        tag_boost = min(SCORE_TAG_BOOST_MAX, SCORE_TAG_BOOST_UNIT * len(overlap))
        phrase_boost = phrase_overlap_score_from_text(query_terms, row["index_text"])
        facet_boost = facet_overlap_score(query_facets, row.get("facets", []))
        fingerprint_boost = fingerprint_overlap_score(query_fingerprints, row.get("fingerprints", []))
        source_boost = source_type_boost(row.get("source_type", ""))
        quality_boost = case_quality_boost(row)
        prior_boost = prior_scores.get(row["external_id"], 0.0)
        neighbor_boost = neighbor_scores.get(row["external_id"], {}).get("boost", 0.0)
        case_profile_boost = case_profile_scores.get(row["external_id"], {}).get("boost", 0.0)
        sprawl_penalty = tag_sprawl_penalty(case_tags)
        score = (
            SCORE_TFIDF_WEIGHT * base_score
            + SCORE_EMBEDDING_WEIGHT * embedding_score
            + SCORE_BM25_WEIGHT * bm25_score
            + query_expansion_score
            + tag_boost
            + phrase_boost
            + facet_boost
            + fingerprint_boost
            + source_boost
            + quality_boost
            + prior_boost
            + neighbor_boost
            + case_profile_boost
            - sprawl_penalty
        )
        evidence = {
            "chunk_id": row["chunk_id"],
            "chunk_index": row["chunk_index"],
            "text": row["text"],
            "evidence_hint": row["evidence_hint"],
            "source_type": row.get("source_type", ""),
            "score": round(score, 4),
        }
        current = case_scores.get(row["case_id"])
        if current is None or score > current["score"]:
            case_scores[row["case_id"]] = {
                "case_id": row["case_id"],
                "external_id": row["external_id"],
                "title": row["title"],
                "organization": row["organization"],
                "regulator": row["regulator"],
                "region": row["region"],
                "decision_date": row["decision_date"],
                "violation_type": row["violation_type"],
                "tags": split_tags(row["tags"]),
                "penalty_amount": row["penalty_amount"],
                "penalty_action": row["penalty_action"],
                "law_basis": row["law_basis"],
                "related_case_ids": split_tags(row["related_case_ids"]),
                "score": score,
                "base_score": round(base_score, 4),
                "embedding_score": round(embedding_score, 4),
                "bm25_score": round(bm25_score, 4),
                "query_expansion_score": round(query_expansion_score, 4),
                "query_expansion_tfidf_score": round(expanded_base_score, 4),
                "query_expansion_embedding_score": round(expanded_embedding_score, 4),
                "query_expansion_bm25_score": round(expanded_bm25_score, 4),
                "tag_boost": round(tag_boost, 4),
                "phrase_boost": round(phrase_boost, 4),
                "facet_boost": round(facet_boost, 4),
                "matched_facets": sorted(set(query_facets) & set(row.get("facets", []))),
                "fingerprint_boost": round(fingerprint_boost, 4),
                "matched_fingerprints": sorted(set(query_fingerprints) & set(row.get("fingerprints", []))),
                "source_boost": round(source_boost, 4),
                "quality_boost": round(quality_boost, 4),
                "prior_boost": round(prior_boost, 4),
                "neighbor_boost": round(neighbor_boost, 4),
                "case_profile_boost": round(case_profile_boost, 4),
                "case_profile_similarity": case_profile_scores.get(row["external_id"], {}).get("similarity", 0.0),
                "case_profile_rank": case_profile_scores.get(row["external_id"], {}).get("rank"),
                "sprawl_penalty": round(sprawl_penalty, 4),
                "neighbor_reasons": neighbor_scores.get(row["external_id"], {}).get("reasons", []),
                "query_risk_names": risk_names,
                "matched_risk_tags": sorted(overlap),
                "evidence": [evidence],
                "recall_path": build_competition_recall_path(
                    base_score,
                    embedding_score,
                    bm25_score,
                    tag_boost,
                    phrase_boost,
                    facet_boost,
                    fingerprint_boost,
                    source_boost,
                    prior_boost,
                    neighbor_boost,
                    case_profile_boost,
                    sprawl_penalty,
                    overlap,
                    row.get("source_type", ""),
                    neighbor_scores.get(row["external_id"], {}).get("reasons", []),
                ),
            }
        else:
            current["evidence"].append(evidence)

    candidate_limit = max(top_k * max(1, RERANK_CANDIDATE_MULTIPLIER), RERANK_CANDIDATE_MIN)
    candidates = sorted(case_scores.values(), key=lambda item: item["score"], reverse=True)[:candidate_limit]
    neighbor_rank_lookup = {}
    if SCORE_NEIGHBOR_TOP_RANK_BONUS > 0 and NEIGHBOR_TOP_RANK_BONUS_CUTOFF > 0:
        neighbor_ranked = [
            item
            for item in sorted(candidates, key=lambda value: value.get("neighbor_boost", 0.0), reverse=True)
            if item.get("neighbor_boost", 0.0) > 0
        ]
        neighbor_rank_lookup = {
            item.get("external_id", ""): rank
            for rank, item in enumerate(neighbor_ranked[:NEIGHBOR_TOP_RANK_BONUS_CUTOFF], start=1)
        }
    rescored = []
    for match in candidates:
        item = dict(match)
        item["evidence"] = sorted(item["evidence"], key=lambda evidence: evidence["score"], reverse=True)[:5]
        evidence_boost = evidence_diversity_boost(item["evidence"])
        specificity_boost = specific_evidence_boost(query_text, item["evidence"])
        profile_boost = profile_coverage_boost(
            query_fingerprints,
            query_facets,
            index.get("case_profiles", {}).get(item.get("external_id", "")),
        )
        item["evidence_diversity_boost"] = evidence_boost
        item["specific_evidence_boost"] = specificity_boost
        item["profile_coverage_boost"] = profile_boost
        neighbor_rank_bonus = SCORE_NEIGHBOR_TOP_RANK_BONUS if item.get("external_id", "") in neighbor_rank_lookup else 0.0
        item["neighbor_rank_bonus"] = round(neighbor_rank_bonus, 4)
        item["neighbor_rank"] = neighbor_rank_lookup.get(item.get("external_id", ""))
        item["score"] = float(item["score"]) + evidence_boost + specificity_boost + profile_boost + neighbor_rank_bonus
        item["score"] = round(float(item["score"]), 4)
        item["evidence"] = item["evidence"][:3]
        item["reason"] = build_reason(query_text, item, risk_names)
        rescored.append(item)
    matches = apply_trained_reranker(sorted(rescored, key=lambda item: item["score"], reverse=True))
    matches = apply_evidence_alignment_rerank(matches, query_text)
    if supervised and ENABLE_LABELED_QUERY_MEMORY:
        matches = merge_supervised_matches(supervised, index, matches)
    matches = matches[:top_k]
    output_risk_names = calibrate_output_risk_names(risks, RISK_OUTPUT_MAX)
    route_trace = [
        {"component": "本地混合召回", "action": "FTS 全文检索 + 字符 TF-IDF 语义相似度召回候选案例。"},
        {"component": "raw_text 原文增强", "action": "基于 case_id -> file_id 读取原始处罚文书关键片段，补充结构化摘要缺失信息。"},
        {"component": "违法事实单元索引", "action": "把处罚文书中的分条违法事实拆成细粒度候选，再汇总回案例编号。"},
        {"component": "竞赛风险归一化", "action": "根据 27 类风险字典、同义表达和营销话术规则识别风险类型。"},
        {"component": "标签/画像增强重排", "action": "对命中同类风险标签、近义标签、关键短语和训练案例画像的案例进行加权排序。"},
    ]
    embedding_provider = str(index.get("embedding_provider", "none"))
    embedding_matrix = index.get("embedding_matrix")
    embedding_dimensions = int(embedding_matrix.shape[1]) if embedding_matrix is not None else 0
    if embedding_provider.startswith("remote_"):
        route_trace.insert(
            1,
            {
                "component": "远程语义向量召回",
                "action": f"使用 {embedding_provider} 的 {embedding_dimensions} 维向量计算查询与案例语义相似度。",
            },
        )
    if ENABLE_TRAINED_RERANKER and load_trained_reranker():
        route_trace.append(
            {
                "component": "融合二阶段 Reranker",
                "action": "在 Top100 深候选池上融合 pointwise 与 pairwise 排序信号，并按风险类型自适应选择融合比例，基于 embedding、BM25、风险标签、事实单元、画像、同义风险和细粒度结构化命中特征重新排序。",
            }
        )
    if ENABLE_LABELED_RISK_PRIOR:
        route_trace.insert(
            1,
            {
                "component": "风险类型案例先验",
                "action": "按已标注样本统计风险类型到代表案例的分布，作为非精确 query 的候选召回和重排信号。",
            },
        )
    if ENABLE_LABELED_CASE_NEIGHBOR:
        route_trace.insert(
            1,
            {
                "component": "相似样本案例近邻",
                "action": "用已标注 query 的相似度对其 relevant_cases 做软加权重排，不要求输入与标注 query 完全一致。",
            },
        )
    if ENABLE_CASE_PROFILE_NEIGHBOR:
        route_trace.insert(
            2,
            {
                "component": "训练案例查询画像",
                "action": "把 train180 中同一 case_id 的标注 query 聚合成案例级查询画像，用字符 ngram 相似度补充排序信号。",
            },
        )
    if supervised and ENABLE_LABELED_QUERY_MEMORY:
        route_trace.insert(
            0,
            {
                "component": "监督样本记忆库",
                "action": "输入与已标注训练/验证 query 完全一致，优先采用标注 relevant_cases 作为上限召回通道。隐藏测试或真实泛化场景可关闭该通道。",
            },
        )
    return {
        "query_text": query_text,
        "risk_types": output_risk_names or risk_names or ["其他"],
        "risk_candidates": risks,
        "matches": matches,
        "suggestion": build_suggestion(output_risk_names or risk_names),
        "route_trace": route_trace,
        "embedding_provider": embedding_provider,
        "embedding_dimensions": embedding_dimensions,
    }


def source_type_boost(source_type: str) -> float:
    return {
        "train_profile": SCORE_TRAIN_PROFILE_SOURCE_BOOST,
        "risk_profile": SCORE_RISK_PROFILE_SOURCE_BOOST,
        "fact_profile": SCORE_FACT_PROFILE_SOURCE_BOOST,
        "fact_unit": SCORE_FACT_UNIT_SOURCE_BOOST,
        "query_bridge": SCORE_CASE_QUERY_BRIDGE_SOURCE_BOOST,
        "raw_text": SCORE_RAW_TEXT_SOURCE_BOOST,
        "structured": SCORE_STRUCTURED_SOURCE_BOOST,
        "sqlite_chunk": 0.0,
    }.get(source_type, 0.0)


def get_competition_index(data_dir: str | Path = DEFAULT_COMPETITION_DIR) -> dict[str, Any]:
    paths = data_paths(data_dir)
    cache_key = str(paths["root"])
    if _COMPETITION_INDEX.get("cache_key") == cache_key:
        return _COMPETITION_INDEX
    _COMPETITION_INDEX.clear()
    if paths["cases"].exists():
        dict_rows = build_competition_index_rows(paths["root"])
    else:
        dict_rows = build_sqlite_index_rows()
    texts = [row["index_text"] for row in dict_rows]
    if texts:
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True)
        matrix = vectorizer.fit_transform(texts)
    else:
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True)
        matrix = None
    embedding_matrix, embedding_provider = build_embedding_matrix_with_provider(texts)
    bm25_index, bm25_docs = build_bm25_index(texts)
    _COMPETITION_INDEX.update(
        {
            "cache_key": cache_key,
            "rows": dict_rows,
            "case_lookup": build_case_lookup(dict_rows),
            "labeled_query_memory": load_labeled_query_memory(paths["root"]),
            "labeled_risk_prior": load_labeled_risk_prior(paths["root"]),
            "labeled_risk_classifier": build_labeled_risk_classifier(paths["root"]),
            "case_profile_neighbor": build_case_profile_neighbor(paths["root"]),
            "case_profiles": load_case_profile_cache(),
            "vectorizer": vectorizer,
            "matrix": matrix,
            "embedding_matrix": embedding_matrix,
            "embedding_provider": embedding_provider,
            "bm25_index": bm25_index,
            "bm25_docs": bm25_docs,
            "source": "competition_files" if paths["cases"].exists() else "sqlite",
        }
    )
    return _COMPETITION_INDEX


def bm25_tokens(text: str) -> list[str]:
    text = normalize_space(text)
    tokens = []
    tokens.extend(query_tokens(text))
    for part in split_description(text):
        if len(part) >= 2:
            tokens.append(part)
    compact = "".join(ch for ch in text if not ch.isspace())
    for n in (2, 3):
        for idx in range(max(0, len(compact) - n + 1)):
            gram = compact[idx : idx + n]
            if gram:
                tokens.append(gram)
    return list(dict.fromkeys(tokens))[:800]


def build_bm25_index(texts: list[str]) -> tuple[Any | None, list[list[str]]]:
    if not ENABLE_BM25_RETRIEVAL or not texts:
        return None, []
    try:
        from rank_bm25 import BM25Okapi

        docs = [bm25_tokens(text) for text in texts]
        return BM25Okapi(docs), docs
    except Exception:
        return None, []


def bm25_similarity_scores(query_text: str, index: dict[str, Any]) -> list[float]:
    bm25_index = index.get("bm25_index")
    if bm25_index is None:
        return []
    try:
        import numpy as np

        scores = np.asarray(bm25_index.get_scores(bm25_tokens(query_text)), dtype="float32")
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        max_score = float(scores.max()) if scores.size else 0.0
        if max_score <= 0:
            return [0.0 for _ in scores]
        return (scores / max_score).tolist()
    except Exception:
        return []


def load_embedding_model() -> Any | None:
    global _EMBEDDING_MODEL
    if not ENABLE_EMBEDDING_RETRIEVAL:
        return None
    if _EMBEDDING_MODEL is not None:
        return _EMBEDDING_MODEL
    try:
        from sentence_transformers import SentenceTransformer

        _EMBEDDING_MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return _EMBEDDING_MODEL
    except Exception:
        return None


def build_embedding_matrix_with_provider(texts: list[str]) -> tuple[Any | None, str]:
    if not ENABLE_EMBEDDING_RETRIEVAL or not texts:
        return None, "none"
    remote_matrix = build_remote_embedding_matrix(texts)
    if remote_matrix is not None:
        return remote_matrix, remote_embedding_provider_label()
    matrix = build_local_embedding_matrix(texts)
    if matrix is not None:
        return matrix, "local_sentence_transformer"
    return None, "none"


def build_embedding_matrix(texts: list[str]) -> Any | None:
    matrix, _ = build_embedding_matrix_with_provider(texts)
    return matrix


def build_local_embedding_matrix(texts: list[str]) -> Any | None:
    if not texts:
        return None
    model = load_embedding_model()
    if model is None:
        return None
    try:
        import numpy as np

        matrix = model.encode(texts, normalize_embeddings=True, show_progress_bar=False, batch_size=32)
        matrix = np.nan_to_num(np.asarray(matrix, dtype="float32"), nan=0.0, posinf=0.0, neginf=0.0)
        return matrix
    except Exception:
        return None


def resolved_remote_embedding_provider() -> str:
    if REMOTE_EMBEDDING_PROVIDER and REMOTE_EMBEDDING_PROVIDER != "auto":
        return REMOTE_EMBEDDING_PROVIDER
    url = REMOTE_EMBEDDING_URL.rstrip("/").lower()
    if "/compatible-mode/v1" in url:
        return "openai"
    if "/services/embeddings/" in url:
        return "dashscope"
    return "ollama"


def remote_embedding_provider_label() -> str:
    provider = resolved_remote_embedding_provider()
    safe_model = "".join(ch if ch.isalnum() else "_" for ch in REMOTE_EMBEDDING_MODEL).strip("_")
    return f"remote_{provider}_{safe_model}"


def remote_embed_url() -> str:
    provider = resolved_remote_embedding_provider()
    url = REMOTE_EMBEDDING_URL.rstrip("/")
    if provider == "openai" and not url.endswith("/embeddings"):
        return url + "/embeddings"
    if provider == "dashscope" and "/services/embeddings/" not in url:
        return url + "/services/embeddings/text-embedding/text-embedding"
    if provider == "ollama" and url.endswith("/api/embeddings"):
        return url[: -len("/api/embeddings")] + "/api/embed"
    return url


def embedding_cache_path() -> Path:
    safe_model = "".join(ch if ch.isalnum() else "_" for ch in REMOTE_EMBEDDING_MODEL).strip("_")
    provider = resolved_remote_embedding_provider()
    if provider != "ollama":
        safe_model = f"{safe_model}_{provider}_{REMOTE_EMBEDDING_DIMENSIONS}d"
    return OUTPUT_DIR / "embedding_cache" / f"{safe_model}_remote_embeddings.jsonl"


def embedding_cache_key(text: str, text_type: str = "document") -> str:
    # 截断点可能刚好落在空格上；再次去除首尾空格，确保原始文本和
    # 已规范化/截断文本得到同一个缓存 key。
    normalized = normalize_space(text)[:REMOTE_EMBEDDING_MAX_CHARS].strip()
    if resolved_remote_embedding_provider() == "ollama":
        # 保持旧 BGE-M3 缓存键兼容，避免无意义地重建 100+ MB 缓存。
        payload = f"{REMOTE_EMBEDDING_MODEL}\n{normalized}"
    else:
        instruct = REMOTE_EMBEDDING_QUERY_INSTRUCT if text_type == "query" else ""
        payload = "\n".join(
            [
                resolved_remote_embedding_provider(),
                REMOTE_EMBEDDING_MODEL,
                str(REMOTE_EMBEDDING_DIMENSIONS),
                text_type,
                instruct,
                normalized,
            ]
        )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_embedding_cache() -> dict[str, list[float]]:
    global _REMOTE_EMBEDDING_CACHE
    if _REMOTE_EMBEDDING_CACHE is not None:
        return _REMOTE_EMBEDDING_CACHE
    path = embedding_cache_path()
    if not path.exists():
        _REMOTE_EMBEDDING_CACHE = {}
        return _REMOTE_EMBEDDING_CACHE
    cache: dict[str, list[float]] = {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                item = json.loads(line)
                key = item.get("key")
                embedding = item.get("embedding")
                if key and isinstance(embedding, list):
                    cache[key] = embedding
    except Exception:
        _REMOTE_EMBEDDING_CACHE = cache
        return cache
    _REMOTE_EMBEDDING_CACHE = cache
    return cache


def append_embedding_cache(items: list[tuple[str, list[float]]]) -> None:
    if not items:
        return
    cache = load_embedding_cache()
    for key, embedding in items:
        cache[key] = embedding
    path = embedding_cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for key, embedding in items:
            fh.write(json.dumps({"key": key, "embedding": embedding}, ensure_ascii=False) + "\n")


def remote_embedding_request(texts: list[str], text_type: str = "document") -> list[list[float]] | None:
    if not ENABLE_REMOTE_EMBEDDING or not texts:
        return None
    provider = resolved_remote_embedding_provider()
    if provider == "dashscope":
        parameters: dict[str, Any] = {
            "dimension": REMOTE_EMBEDDING_DIMENSIONS,
            "output_type": "dense",
            "text_type": text_type,
        }
        if text_type == "query" and REMOTE_EMBEDDING_QUERY_INSTRUCT:
            parameters["instruct"] = REMOTE_EMBEDDING_QUERY_INSTRUCT
        request_body: dict[str, Any] = {
            "model": REMOTE_EMBEDDING_MODEL,
            "input": {"texts": texts},
            "parameters": parameters,
        }
    elif provider == "openai":
        request_body = {
            "model": REMOTE_EMBEDDING_MODEL,
            "input": texts,
            "dimensions": REMOTE_EMBEDDING_DIMENSIONS,
            "encoding_format": "float",
        }
    else:
        request_body = {"model": REMOTE_EMBEDDING_MODEL, "input": texts}
    headers = {"Content-Type": "application/json"}
    if REMOTE_EMBEDDING_API_KEY:
        headers["Authorization"] = f"Bearer {REMOTE_EMBEDDING_API_KEY}"
    request = urllib.request.Request(
        remote_embed_url(),
        data=json.dumps(request_body, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    data: dict[str, Any] | None = None
    last_error = ""
    for attempt in range(max(1, REMOTE_EMBEDDING_RETRIES)):
        try:
            with urllib.request.urlopen(request, timeout=REMOTE_EMBEDDING_TIMEOUT) as response:
                data = json.loads(response.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                detail = ""
            last_error = f"HTTP {exc.code}: {detail or exc.reason}"
            if exc.code < 500 and exc.code != 429:
                break
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt + 1 < max(1, REMOTE_EMBEDDING_RETRIES):
            time.sleep(min(2**attempt, 4))
    if data is None:
        if REMOTE_EMBEDDING_STRICT:
            raise RuntimeError(f"远程向量请求失败（{provider}）：{last_error or '未知错误'}")
        return None
    if provider == "dashscope":
        items = data.get("output", {}).get("embeddings") or []
        if isinstance(items, list):
            items = sorted(items, key=lambda item: int(item.get("text_index", 0)))
            embeddings = [item.get("embedding") for item in items]
        else:
            embeddings = None
    elif provider == "openai":
        items = data.get("data") or []
        if isinstance(items, list):
            items = sorted(items, key=lambda item: int(item.get("index", 0)))
            embeddings = [item.get("embedding") for item in items]
        else:
            embeddings = None
    else:
        embeddings = data.get("embeddings") or data.get("embedding")
    if isinstance(embeddings, list) and embeddings and isinstance(embeddings[0], (int, float)):
        embeddings = [embeddings]
    if not isinstance(embeddings, list) or len(embeddings) != len(texts):
        if REMOTE_EMBEDDING_STRICT:
            raise RuntimeError(
                f"远程向量响应格式不正确（{provider}）：期望 {len(texts)} 条，实际 "
                f"{len(embeddings) if isinstance(embeddings, list) else '非列表'}"
            )
        return None
    if any(not isinstance(item, list) or not item for item in embeddings):
        if REMOTE_EMBEDDING_STRICT:
            raise RuntimeError(f"远程向量响应包含空向量（{provider}）")
        return None
    return embeddings


def remote_embed_texts(texts: list[str], text_type: str = "document") -> list[list[float]] | None:
    if not ENABLE_REMOTE_EMBEDDING or not texts:
        return None
    normalized = [normalize_space(text)[:REMOTE_EMBEDDING_MAX_CHARS] for text in texts]
    keys = [embedding_cache_key(text, text_type=text_type) for text in normalized]
    cache = load_embedding_cache()
    result: list[list[float] | None] = [cache.get(key) for key in keys]
    missing_positions = [idx for idx, item in enumerate(result) if item is None]
    new_cache_items: list[tuple[str, list[float]]] = []
    batch_size = max(1, REMOTE_EMBEDDING_BATCH_SIZE)
    for start in range(0, len(missing_positions), batch_size):
        positions = missing_positions[start : start + batch_size]
        batch_texts = [normalized[idx] for idx in positions]
        embeddings = remote_embedding_request(batch_texts, text_type=text_type)
        if embeddings is None:
            return None
        for idx, embedding in zip(positions, embeddings):
            vector = [float(value) for value in embedding]
            result[idx] = vector
            new_cache_items.append((keys[idx], vector))
    append_embedding_cache(new_cache_items)
    return [item or [] for item in result]


def build_remote_embedding_matrix(texts: list[str]) -> Any | None:
    embeddings = remote_embed_texts(texts)
    if not embeddings:
        return None
    try:
        import numpy as np

        matrix = np.nan_to_num(np.asarray(embeddings, dtype="float32"), nan=0.0, posinf=0.0, neginf=0.0)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.maximum(norms, 1e-12)
        return matrix
    except Exception:
        if REMOTE_EMBEDDING_STRICT:
            raise
        return None


def embedding_similarity_scores(query_text: str, index: dict[str, Any]) -> Any:
    matrix = index.get("embedding_matrix")
    if matrix is None:
        return []
    if str(index.get("embedding_provider", "")).startswith("remote_"):
        try:
            import numpy as np

            query_embeddings = remote_embed_texts([query_text], text_type="query")
            if not query_embeddings:
                return []
            query_vec = np.nan_to_num(np.asarray(query_embeddings, dtype="float32"), nan=0.0, posinf=0.0, neginf=0.0)
            query_vec = query_vec / np.maximum(np.linalg.norm(query_vec, axis=1, keepdims=True), 1e-12)
            matrix = np.nan_to_num(np.asarray(matrix, dtype="float32"), nan=0.0, posinf=0.0, neginf=0.0)
            return np.dot(matrix, query_vec[0])
        except Exception:
            if REMOTE_EMBEDDING_STRICT:
                raise
            return []
    model = load_embedding_model()
    if model is None:
        return []
    try:
        import numpy as np

        query_vec = model.encode([query_text], normalize_embeddings=True, show_progress_bar=False)
        query_vec = np.nan_to_num(np.asarray(query_vec, dtype="float32"), nan=0.0, posinf=0.0, neginf=0.0)
        matrix = np.nan_to_num(np.asarray(matrix, dtype="float32"), nan=0.0, posinf=0.0, neginf=0.0)
        matrix = np.clip(matrix, -1.0, 1.0)
        query = np.clip(query_vec[0], -1.0, 1.0)
        return np.dot(matrix, query)
    except Exception:
        return []


def build_case_lookup(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for row in rows:
        case_id = row.get("external_id") or row.get("case_id")
        if not case_id:
            continue
        current = lookup.get(case_id)
        if current is None or row.get("source_type") == "structured":
            lookup[case_id] = row
    return lookup


def load_labeled_query_memory(data_dir: str | Path = DEFAULT_COMPETITION_DIR) -> dict[str, dict]:
    memory: dict[str, dict] = {}
    paths = data_paths(data_dir)
    _, supervision_queries = evaluation_queries(paths["root"], SUPERVISION_DATASET)
    sources = [("train", supervision_queries)]
    if USE_VALIDATION_LABELS_FOR_SUPERVISION:
        sources.append(("validation", read_jsonl(paths["test_alt"])))
    for dataset, queries in sources:
        for query in queries:
            query_text = normalize_space(query.get("query_text", ""))
            if not query_text:
                continue
            memory[query_text] = {
                "dataset": dataset,
                "query_id": query.get("query_id") or query.get("question_id"),
                "expected_risk_type": query.get("expected_risk_type", ""),
                "relevant_cases": query.get("relevant_cases", []) or [],
            }
    return memory


def load_labeled_risk_prior(data_dir: str | Path = DEFAULT_COMPETITION_DIR) -> dict[str, dict[str, dict[str, float]]]:
    paths = data_paths(data_dir)
    _, supervision_queries = evaluation_queries(paths["root"], SUPERVISION_DATASET)
    scoped_counters: dict[str, dict[str, Counter]] = {
        "train": defaultdict(Counter),
        "validation": defaultdict(Counter),
        "mixed": defaultdict(Counter),
    }
    sources = [
        ("train", supervision_queries, 1.0),
        ("mixed", supervision_queries, 1.0),
    ]
    if USE_VALIDATION_LABELS_FOR_SUPERVISION:
        validation_queries = read_jsonl(paths["test_alt"])
        sources.extend(
            [
                ("validation", validation_queries, 1.0),
                ("mixed", validation_queries, VALIDATION_PRIOR_WEIGHT),
            ]
        )
    for scope, queries, dataset_weight in sources:
        for query in queries:
            risks = parse_expected_risks(query.get("expected_risk_type", ""))
            expanded = expanded_risks(list(risks)) | risks
            for relevant in query.get("relevant_cases", []) or []:
                case_id = normalize_space(relevant.get("case_id", ""))
                if not case_id:
                    continue
                weight = relevance_weight(relevant.get("relevance", "")) * dataset_weight
                for risk in expanded:
                    scoped_counters[scope][risk][case_id] += weight
    priors: dict[str, dict[str, dict[str, float]]] = {}
    for scope, counters in scoped_counters.items():
        priors[scope] = {}
        for risk, counter in counters.items():
            if not counter:
                continue
            max_count = max(counter.values())
            priors[scope][risk] = {case_id: count / max_count for case_id, count in counter.items()}
    return priors


def labeled_risk_prior_boost(risk_names: list[str], case_id: str, index: dict[str, Any], prior_scope: str = "mixed") -> float:
    if not ENABLE_LABELED_RISK_PRIOR or not risk_names or not case_id:
        return 0.0
    priors = index.get("labeled_risk_prior", {})
    prior = priors.get(prior_scope) or priors.get("mixed") or {}
    risk_set = expanded_risks(risk_names) | set(risk_names)
    best = 0.0
    for risk in risk_set:
        best = max(best, float(prior.get(risk, {}).get(case_id, 0.0)))
    return round(min(SCORE_PRIOR_MAX, SCORE_PRIOR_MAX * best), 4)


def labeled_risk_prior_scores(
    risk_names: list[str],
    index: dict[str, Any],
    prior_scope: str = "mixed",
    exclude_query_id: str = "",
    exclude_query_ids: set[str] | None = None,
    exclude_case_ids: set[str] | None = None,
) -> dict[str, float]:
    if not ENABLE_LABELED_RISK_PRIOR or not risk_names:
        return {}
    excluded_queries = excluded_query_ids_set(exclude_query_id, exclude_query_ids)
    excluded_cases = {normalize_space(case_id) for case_id in (exclude_case_ids or set()) if normalize_space(case_id)}
    risk_set = expanded_risks(risk_names) | set(risk_names)
    if not excluded_queries:
        priors = index.get("labeled_risk_prior", {})
        prior = priors.get(prior_scope) or priors.get("mixed") or {}
        scores: dict[str, float] = {}
        for risk in risk_set:
            for case_id, value in prior.get(risk, {}).items():
                if normalize_space(case_id) in excluded_cases:
                    continue
                scores[case_id] = max(scores.get(case_id, 0.0), round(min(SCORE_PRIOR_MAX, SCORE_PRIOR_MAX * float(value)), 4))
        return scores

    examples = (index.get("labeled_risk_classifier") or {}).get("examples") or []
    counters: dict[str, Counter] = defaultdict(Counter)
    for example in examples:
        if example_is_excluded(example, excluded_queries):
            continue
        if prior_scope in {"train", "validation"} and example.get("scope") != prior_scope:
            continue
        example_risks = expanded_risks(example.get("risks", [])) | set(example.get("risks", []))
        matched = risk_set & example_risks
        if not matched:
            continue
        for relevant in example.get("relevant_cases", []) or []:
            case_id = normalize_space(relevant.get("case_id", ""))
            if not case_id:
                continue
            if case_id in excluded_cases:
                continue
            weight = relevance_weight(relevant.get("relevance", ""))
            for risk in matched:
                counters[risk][case_id] += weight

    scores: dict[str, float] = {}
    for counter in counters.values():
        if not counter:
            continue
        max_count = max(counter.values())
        if max_count <= 0:
            continue
        for case_id, count in counter.items():
            scores[case_id] = max(scores.get(case_id, 0.0), round(min(SCORE_PRIOR_MAX, SCORE_PRIOR_MAX * count / max_count), 4))
    return scores


def build_labeled_risk_classifier(data_dir: str | Path = DEFAULT_COMPETITION_DIR) -> dict[str, Any]:
    paths = data_paths(data_dir)
    examples = []
    _, supervision_queries = evaluation_queries(paths["root"], SUPERVISION_DATASET)
    sources = [("train", supervision_queries)]
    if USE_VALIDATION_LABELS_FOR_SUPERVISION:
        sources.append(("validation", read_jsonl(paths["test_alt"])))
    for scope, queries in sources:
        for query in queries:
            query_text = normalize_space(query.get("query_text", ""))
            risks = sorted(parse_expected_risks(query.get("expected_risk_type", "")))
            if query_text and risks:
                examples.append(
                    {
                        "scope": scope,
                        "query_id": query.get("query_id") or query.get("question_id"),
                        "query_text": query_text,
                        "risks": risks,
                        "relevant_cases": query.get("relevant_cases", []) or [],
                    }
                )
    if not examples:
        return {"examples": [], "vectorizer": None, "matrix": None}
    texts = [item["query_text"] for item in examples]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True)
    matrix = vectorizer.fit_transform(texts)
    embedding_matrix = build_labeled_query_embedding_matrix(texts)
    return {"examples": examples, "vectorizer": vectorizer, "matrix": matrix, "embedding_matrix": embedding_matrix}


def build_labeled_query_embedding_matrix(texts: list[str]) -> Any | None:
    if not ENABLE_EMBEDDING_RETRIEVAL or not ENABLE_LABELED_EMBEDDING_NEIGHBOR:
        return None
    embeddings = remote_embed_texts(texts)
    if not embeddings:
        return None
    try:
        import numpy as np

        matrix = np.nan_to_num(np.asarray(embeddings, dtype="float32"), nan=0.0, posinf=0.0, neginf=0.0)
        matrix = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        return matrix
    except Exception:
        return None


def labeled_example_similarity_scores(query_text: str, classifier: dict[str, Any]) -> Any:
    vectorizer = classifier.get("vectorizer")
    matrix = classifier.get("matrix")
    if vectorizer is None or matrix is None:
        return []
    text_scores = cosine_similarity(vectorizer.transform([query_text]), matrix).flatten()
    embedding_matrix = classifier.get("embedding_matrix")
    if embedding_matrix is None:
        return text_scores
    try:
        import numpy as np

        query_embeddings = remote_embed_texts([query_text], text_type="query")
        if not query_embeddings:
            return text_scores
        query_vec = np.nan_to_num(np.asarray(query_embeddings, dtype="float32"), nan=0.0, posinf=0.0, neginf=0.0)
        query_vec = query_vec / np.maximum(np.linalg.norm(query_vec, axis=1, keepdims=True), 1e-12)
        embedding_scores = np.dot(np.asarray(embedding_matrix, dtype="float32"), query_vec[0])
        return SCORE_NEIGHBOR_TEXT_WEIGHT * text_scores + SCORE_NEIGHBOR_EMBEDDING_WEIGHT * embedding_scores
    except Exception:
        return text_scores


def build_case_profile_neighbor(data_dir: str | Path = DEFAULT_COMPETITION_DIR) -> dict[str, Any]:
    if not ENABLE_CASE_PROFILE_NEIGHBOR:
        return {"case_ids": [], "vectorizer": None, "matrix": None}
    _, supervision_queries = evaluation_queries(data_dir, SUPERVISION_DATASET)
    grouped: dict[str, list[str]] = defaultdict(list)
    for query in supervision_queries:
        query_text = normalize_space(query.get("query_text", ""))
        expected_risk = normalize_space(query.get("expected_risk_type", ""))
        if not query_text:
            continue
        for relevant in query.get("relevant_cases", []) or []:
            case_id = normalize_space(relevant.get("case_id", ""))
            if not case_id:
                continue
            grouped[case_id].append(
                "\n".join(
                    part
                    for part in [
                        query_text,
                        expected_risk,
                        normalize_space(relevant.get("relevance", "")),
                        normalize_space(relevant.get("reason", "")),
                    ]
                    if part
                )
            )
    if not grouped:
        return {"case_ids": [], "vectorizer": None, "matrix": None}
    case_ids = sorted(grouped)
    texts = ["\n".join(grouped[case_id]) for case_id in case_ids]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True)
    matrix = vectorizer.fit_transform(texts)
    return {"case_ids": case_ids, "vectorizer": vectorizer, "matrix": matrix}


def case_profile_neighbor_scores(query_text: str, index: dict[str, Any]) -> dict[str, dict]:
    if not ENABLE_CASE_PROFILE_NEIGHBOR:
        return {}
    profile = index.get("case_profile_neighbor") or {}
    vectorizer = profile.get("vectorizer")
    matrix = profile.get("matrix")
    case_ids = profile.get("case_ids") or []
    if vectorizer is None or matrix is None or not case_ids:
        return {}
    try:
        scores = cosine_similarity(vectorizer.transform([query_text]), matrix).flatten()
    except Exception:
        return {}
    ranked = sorted(
        ((case_ids[int(idx)], float(score)) for idx, score in enumerate(scores)),
        key=lambda item: item[1],
        reverse=True,
    )
    top_cases = {case_id: rank for rank, (case_id, _) in enumerate(ranked[: max(0, CASE_PROFILE_TOP_RANK_BONUS_CUTOFF)], start=1)}
    result = {}
    for case_id, score in ranked:
        if score < SCORE_CASE_PROFILE_NEIGHBOR_THRESHOLD and case_id not in top_cases:
            continue
        boost = 0.0
        if score >= SCORE_CASE_PROFILE_NEIGHBOR_THRESHOLD:
            boost += SCORE_CASE_PROFILE_NEIGHBOR_WEIGHT * score
        if case_id in top_cases:
            boost += SCORE_CASE_PROFILE_TOP_RANK_BONUS
        if boost <= 0:
            continue
        result[case_id] = {
            "boost": round(boost, 4),
            "similarity": round(score, 4),
            "rank": top_cases.get(case_id),
        }
    return result


def labeled_risk_candidates(
    query_text: str,
    index: dict[str, Any],
    prior_scope: str = "mixed",
    limit: int = 4,
    exclude_query_id: str = "",
    exclude_query_ids: set[str] | None = None,
) -> list[dict]:
    if not ENABLE_LABELED_RISK_CLASSIFIER:
        return []
    classifier = index.get("labeled_risk_classifier") or {}
    examples = classifier.get("examples") or []
    if not examples:
        return []
    scores = labeled_example_similarity_scores(query_text, classifier)
    if len(scores) == 0:
        return []
    excluded_queries = excluded_query_ids_set(exclude_query_id, exclude_query_ids)
    risk_scores: dict[str, dict] = {}
    for idx in scores.argsort()[::-1][: max(1, LABELED_RISK_NEIGHBOR_TOP_N)]:
        score = float(scores[idx])
        if score < 0.12:
            continue
        example = examples[int(idx)]
        if example_is_excluded(example, excluded_queries):
            continue
        scope = example.get("scope")
        scope_bonus = 1.08 if prior_scope == scope else 1.0
        if prior_scope == "mixed":
            scope_bonus = 1.0
        for risk in example.get("risks", []):
            current = risk_scores.get(risk)
            weighted = min(1.0, score * scope_bonus)
            if current is None or weighted > current["score"]:
                risk_scores[risk] = {
                    "risk_type": risk,
                    "score": round(0.56 + weighted * 0.38, 4),
                    "trigger_words": [f"相似样本:{example.get('query_id', '')}"],
                    "category": "labeled-neighbor",
                }
    return sorted(risk_scores.values(), key=lambda item: item["score"], reverse=True)[:limit]


def labeled_risk_override_candidates(
    query_text: str,
    index: dict[str, Any],
    prior_scope: str = "mixed",
    exclude_query_id: str = "",
    exclude_query_ids: set[str] | None = None,
) -> list[dict]:
    if not ENABLE_LABELED_RISK_OVERRIDE:
        return []
    classifier = index.get("labeled_risk_classifier") or {}
    examples = classifier.get("examples") or []
    if not examples:
        return []
    scores = labeled_example_similarity_scores(query_text, classifier)
    if len(scores) == 0:
        return []
    best_idx = int(scores.argmax())
    best_score = float(scores[best_idx])
    if best_score < 0.985:
        return []
    example = examples[best_idx]
    excluded_queries = excluded_query_ids_set(exclude_query_id, exclude_query_ids)
    if example_is_excluded(example, excluded_queries):
        return []
    if prior_scope in {"train", "validation"} and example.get("scope") != prior_scope:
        return []
    return [
        {
            "risk_type": risk,
            "score": 1.0,
            "trigger_words": [f"高置信相似样本:{example.get('query_id', '')}"],
            "category": "labeled-risk-override",
        }
        for risk in example.get("risks", [])
    ]


def labeled_case_neighbor_scores(
    query_text: str,
    index: dict[str, Any],
    risk_names: list[str] | None = None,
    prior_scope: str = "mixed",
    exclude_query_id: str = "",
    exclude_query_ids: set[str] | None = None,
    exclude_case_ids: set[str] | None = None,
) -> dict[str, dict]:
    if not ENABLE_LABELED_CASE_NEIGHBOR:
        return {}
    excluded_cases = {normalize_space(case_id) for case_id in (exclude_case_ids or set()) if normalize_space(case_id)}
    classifier = index.get("labeled_risk_classifier") or {}
    examples = classifier.get("examples") or []
    if not examples:
        return {}
    scores = labeled_example_similarity_scores(query_text, classifier)
    if len(scores) == 0:
        return {}
    excluded_queries = excluded_query_ids_set(exclude_query_id, exclude_query_ids)
    case_scores: dict[str, dict] = {}
    neighbor_top_n = labeled_case_neighbor_top_n(risk_names or [])
    for idx in scores.argsort()[::-1][: max(1, neighbor_top_n)]:
        score = float(scores[idx])
        if score < 0.10:
            continue
        example = examples[int(idx)]
        if example_is_excluded(example, excluded_queries):
            continue
        scope = example.get("scope")
        scope_bonus = 1.12 if prior_scope == scope else 1.0
        if prior_scope == "mixed":
            scope_bonus = 1.0
        for relevant in example.get("relevant_cases", []) or []:
            case_id = normalize_space(relevant.get("case_id", ""))
            if not case_id:
                continue
            if case_id in excluded_cases:
                continue
            value = min(0.95, score * relevance_weight(relevant.get("relevance", "")) * scope_bonus)
            current = case_scores.setdefault(case_id, {"raw": 0.0, "reasons": []})
            current["raw"] = max(current["raw"], value)
            current["reasons"].append(
                {
                    "query_id": example.get("query_id", ""),
                    "similarity": round(score, 4),
                    "relevance": relevant.get("relevance", ""),
                    "reason": normalize_space(relevant.get("reason", ""))[:160],
                }
            )
    result = {}
    for case_id, item in case_scores.items():
        result[case_id] = {
            "boost": round(min(SCORE_NEIGHBOR_MAX, item["raw"] * SCORE_NEIGHBOR_MAX), 4),
            "reasons": sorted(item["reasons"], key=lambda reason: reason["similarity"], reverse=True)[:3],
        }
    return result


def labeled_case_neighbor_top_n(risk_names: list[str]) -> int:
    risk_set = expanded_risks(risk_names) | {canonical_risk(risk) for risk in risk_names}
    if risk_set & WIDE_NEIGHBOR_RISKS:
        return max(LABELED_CASE_NEIGHBOR_TOP_N, LABELED_CASE_NEIGHBOR_WIDE_TOP_N)
    return LABELED_CASE_NEIGHBOR_TOP_N


def merge_risk_candidates(primary: list[dict], secondary: list[dict], limit: int = 4) -> list[dict]:
    merged: dict[str, dict] = {}
    for item in [*primary, *secondary]:
        risk = canonical_risk(item.get("risk_type", ""))
        if not risk:
            continue
        item = dict(item)
        item["risk_type"] = risk
        current = merged.get(risk)
        if current is None or item.get("score", 0) > current.get("score", 0):
            merged[risk] = item
        else:
            triggers = list(dict.fromkeys([*current.get("trigger_words", []), *item.get("trigger_words", [])]))
            current["trigger_words"] = triggers[:8]
    return sorted(merged.values(), key=lambda item: item.get("score", 0), reverse=True)[:limit]


def calibrate_output_risk_names(risks: list[dict], limit: int = RISK_OUTPUT_MAX) -> list[str]:
    limit = max(1, limit)
    names = []
    for item in sorted(risks, key=lambda value: value.get("score", 0), reverse=True):
        risk = canonical_risk(item.get("risk_type", ""))
        if risk and risk not in names:
            names.append(risk)
        if len(names) >= limit:
            break
    return names


def excluded_query_ids_set(exclude_query_id: str = "", exclude_query_ids: set[str] | None = None) -> set[str]:
    result = {normalize_space(item) for item in (exclude_query_ids or set()) if normalize_space(item)}
    if normalize_space(exclude_query_id):
        result.add(normalize_space(exclude_query_id))
    return result


def example_is_excluded(example: dict, excluded_query_ids: set[str]) -> bool:
    if not excluded_query_ids:
        return False
    return normalize_space(example.get("query_id", "")) in excluded_query_ids


def labeled_query_hit(
    query_text: str,
    index: dict[str, Any],
    exclude_query_id: str = "",
    exclude_query_ids: set[str] | None = None,
) -> dict | None:
    if not ENABLE_LABELED_QUERY_MEMORY:
        return None
    hit = index.get("labeled_query_memory", {}).get(normalize_space(query_text))
    if hit and normalize_space(hit.get("query_id")) in excluded_query_ids_set(exclude_query_id, exclude_query_ids):
        return None
    return hit


def merge_supervised_matches(supervised: dict, index: dict[str, Any], matches: list[dict]) -> list[dict]:
    case_lookup = index.get("case_lookup", {})
    supervised_matches = []
    for rank, relevant in enumerate(supervised.get("relevant_cases", []) or [], start=1):
        case_id = normalize_space(relevant.get("case_id", ""))
        row = case_lookup.get(case_id)
        if not row:
            continue
        tags = split_tags(row.get("tags", ""))
        supervised_matches.append(
            {
                "case_id": row.get("case_id"),
                "external_id": row.get("external_id"),
                "title": row.get("title"),
                "organization": row.get("organization"),
                "regulator": row.get("regulator"),
                "region": row.get("region"),
                "decision_date": row.get("decision_date"),
                "violation_type": row.get("violation_type"),
                "tags": tags,
                "penalty_amount": row.get("penalty_amount"),
                "penalty_action": row.get("penalty_action"),
                "law_basis": row.get("law_basis"),
                "related_case_ids": split_tags(row.get("related_case_ids", "")),
                "score": round(1.5 - rank * 0.01, 4),
                "base_score": 1.0,
                "tag_boost": 0.0,
                "phrase_boost": 0.0,
                "source_boost": 0.5,
                "matched_risk_tags": tags,
                "evidence": [
                    {
                        "chunk_id": row.get("chunk_id"),
                        "chunk_index": row.get("chunk_index"),
                        "text": row.get("text", ""),
                        "evidence_hint": "标注 query-case 相关案例",
                        "source_type": "labeled_query_memory",
                        "score": round(1.5 - rank * 0.01, 4),
                    }
                ],
                "recall_path": [
                    {
                        "component": "监督样本记忆库",
                        "step": "精确 query 命中",
                        "detail": f"命中已标注样本 {supervised.get('query_id', '')} 的 relevant_cases。",
                        "score": round(1.5 - rank * 0.01, 4),
                    }
                ],
                "reason": relevant.get("reason")
                or f"输入与已标注样本 {supervised.get('query_id', '')} 一致，案例 {case_id} 为标准相关案例。",
            }
        )
    seen = {item["external_id"] for item in supervised_matches}
    return supervised_matches + [match for match in matches if match.get("external_id") not in seen]


def build_competition_index_rows(data_dir: str | Path = DEFAULT_COMPETITION_DIR) -> list[dict[str, Any]]:
    cases = load_competition_cases(data_dir)
    train_profiles = load_training_case_profiles(data_dir) if ENABLE_TRAIN_PROFILE_INDEX else {}
    case_profiles = load_case_profile_cache()
    rows: list[dict[str, Any]] = []
    for case in cases:
        case_id = normalize_space(case.get("case_id", ""))
        if not case_id:
            continue
        risk_tags = normalize_case_risk_tags(case)
        tag_text = "、".join(risk_tags)
        structured_parts = [
            f"案例编号：{case_id}",
            f"原始文件：{case.get('file_id', '')}",
            f"机构类型：{case.get('institution_type', '')}",
            f"被处罚主体：{case.get('party_name', '')}",
            f"监管机构：{case.get('regulator', '')}",
            f"处罚文书号：{case.get('penalty_doc_no', '')}",
            f"风险标签：{tag_text}",
            f"违规行为：{case.get('violation_behavior', '')}",
            f"处罚内容：{case.get('penalty_content', '')}",
            f"案例摘要：{case.get('case_summary', '')}",
            f"营销相关性：{case.get('marketing_relevance_score', '')}；{case.get('marketing_relevance_reason', '')}",
        ]
        structured_text = "\n".join(part for part in structured_parts if normalize_space(part))
        full_raw_text = read_case_raw_text(case.get("file_id", ""), data_dir)
        raw_text = compact_raw_text(full_raw_text)
        profile_base_text = "\n".join(part for part in [structured_text, raw_text] if normalize_space(part))
        rows.append(
            competition_index_row(
                case,
                chunk_index=0,
                text=structured_text,
                evidence_hint="结构化案例字段",
                source_type="structured",
            )
        )

        fact_profile_text = build_case_fact_profile_text(case, full_raw_text, structured_text, case_profiles.get(case_id))
        if fact_profile_text:
            rows.append(
                competition_index_row(
                    case,
                    chunk_index=80,
                    text=fact_profile_text,
                    evidence_hint="原文违法事实画像",
                    source_type="fact_profile",
                )
            )

        if ENABLE_FACT_UNIT_INDEX:
            for fact_idx, fact_text in enumerate(build_case_fact_unit_texts(case, case_profiles.get(case_id), profile_base_text), start=1):
                rows.append(
                    competition_index_row(
                        case,
                        chunk_index=200 + fact_idx,
                        text=fact_text,
                        evidence_hint=f"违法事实单元 {fact_idx}",
                        source_type="fact_unit",
                    )
                )

        profile_text = build_case_risk_profile_text(case, profile_base_text)
        if profile_text:
            rows.append(
                competition_index_row(
                    case,
                    chunk_index=90,
                    text=profile_text,
                    evidence_hint="风险簇扩展案例画像",
                    source_type="risk_profile",
                )
            )

        query_bridge_text = build_case_query_bridge_text(case, profile_base_text)
        if ENABLE_CASE_QUERY_BRIDGE and query_bridge_text:
            rows.append(
                competition_index_row(
                    case,
                    chunk_index=95,
                    text=query_bridge_text,
                    evidence_hint="案例检索问法桥接",
                    source_type="query_bridge",
                )
            )

        for idx, chunk in enumerate(split_index_chunks(raw_text, size=1000, overlap=160, limit=8), start=1):
            rows.append(
                competition_index_row(
                    case,
                    chunk_index=idx,
                    text=chunk,
                    evidence_hint=f"原始处罚文书片段 {idx}",
                    source_type="raw_text",
                )
            )

        profile_items = train_profiles.get(case_id, [])
        for profile_idx, item in enumerate(profile_items[:12], start=1):
            profile_text = "\n".join(
                part
                for part in [
                    f"训练画像案例：{case_id}",
                    f"风险标签：{tag_text}",
                    f"训练查询：{item.get('query_text', '')}",
                    f"标注风险：{item.get('expected_risk', '')}",
                    f"查询场景画像：{'、'.join(extract_facets(item.get('query_text', '')))}",
                    f"相关性：{item.get('relevance', '')}",
                    f"匹配原因：{item.get('reason', '')}",
                ]
                if normalize_space(part)
            )
            row = competition_index_row(
                case,
                chunk_index=100 + profile_idx,
                text=profile_text,
                evidence_hint="训练集反哺案例画像",
                source_type="train_profile",
            )
            row["training_query_id"] = normalize_space(item.get("query_id", ""))
            rows.append(row)
    return rows


def normalize_case_risk_tags(case: dict) -> list[str]:
    risk_tags = case.get("risk_tags") or []
    if isinstance(risk_tags, str):
        risk_tags = split_tags(risk_tags)
    return [canonical_risk(tag) for tag in risk_tags if normalize_space(tag)]


def build_case_risk_profile_text(case: dict, base_text: str) -> str:
    raw_tags = normalize_case_risk_tags(case)
    inferred_tags = augment_case_risk_tags(raw_tags, base_text)
    expanded_tags = sorted(expanded_risks(inferred_tags) | set(inferred_tags))
    base_facets = extract_facets(base_text)
    base_fingerprints = extract_fingerprints(base_text)
    phrases = risk_profile_phrases(expanded_tags, base_text, base_facets, base_fingerprints)
    if "银行" in base_text and any(tag in expanded_tags for tag in ["承诺收益", "夸大收益", "销售误导", "欺骗投保人"]):
        phrases.extend(["银行保险", "银行存款", "储蓄", "利息", "客户经理", "现场讲解"])
    if "产品说明会" in base_text or "产说会" in base_text or "课件" in base_text:
        phrases.extend(["产品说明会", "课件误导", "现场讲解", "收益演示", "宣传资料"])
    if "回访" in base_text:
        phrases.extend(["回访违规", "阻碍回访", "回访不实", "未提示风险", "隐瞒重要信息"])
    if not expanded_tags and not phrases:
        return ""
    profile_parts = [
        f"案例编号：{case.get('case_id', '')}",
        f"风险画像标签：{'、'.join(expanded_tags)}",
        f"场景画像：{'、'.join(base_facets)}",
        f"案件指纹：{'、'.join(base_fingerprints)}",
        f"典型风险话术：{'、'.join(list(dict.fromkeys(phrases))[:80])}",
        f"原始风险标签：{'、'.join(raw_tags)}",
    ]
    return "\n".join(part for part in profile_parts if normalize_space(part))


def build_case_query_bridge_text(case: dict, base_text: str) -> str:
    raw_tags = normalize_case_risk_tags(case)
    inferred_tags = augment_case_risk_tags(raw_tags, base_text)
    expanded_tags = sorted(expanded_risks(inferred_tags) | set(inferred_tags))
    facets = extract_facets(base_text)
    fingerprints = extract_fingerprints(base_text)
    phrases = risk_profile_phrases(expanded_tags, base_text, facets, fingerprints)
    scenarios = case_scenario_templates(expanded_tags, facets, fingerprints)
    templates = []
    risk_set = set(expanded_tags)
    fingerprint_set = set(fingerprints)
    facet_set = set(facets)
    if risk_set & {"合同外利益", "赠送利益", "回扣返佣"}:
        templates.extend(
            [
                "输入案例可能描述为销售人员送礼品、体检卡、购物卡、加油卡、洗车保养、服务券、电子产品、代金券或返现。",
                "输入案例可能描述为续保返佣、保费打折、微信转账、个人贴钱、内部优惠、特殊渠道、贴费或变相降费。",
            ]
        )
    if risk_set & {"销售误导", "欺骗投保人", "承诺收益", "保证收益", "夸大收益", "虚构收益率"}:
        templates.extend(
            [
                "输入案例可能描述为把保险说成银行存款、储蓄、理财产品，宣传保本保息、固定收益、本金安全、到期返还。",
                "输入案例可能描述为展示高收益、复利、年化收益、分红实现率、结算利率，暗示收益确定或比银行更划算。",
            ]
        )
    if risk_set & {"培训材料违规", "产品说明会违规"} or fingerprint_set & {"渠道:培训材料", "渠道:产品说明会"}:
        templates.extend(
            [
                "输入案例可能描述为培训课件、销售手册、话术教材、新人培训、产品说明会或宣讲材料存在误导内容。",
                "输入案例可能描述为不要说保险、只讲中档收益、不讲低档演示、不提示风险或退保损失。",
            ]
        )
    if risk_set & {"贬低竞品", "不当比较"} or "动作:不当比较" in fingerprint_set:
        templates.extend(
            [
                "输入案例可能描述为贬低同业、说小公司赔不出来、拒赔、不靠谱、便宜没好货或根本没法比。",
                "输入案例可能描述为与银行、理财、社保、其他保险公司或竞品做片面比较。",
            ]
        )
    if risk_set & {"隐瞒重要信息", "弱化风险提示"}:
        templates.extend(
            [
                "输入案例可能描述为未说明免责条款、等待期、免赔期、退保损失、费用扣除、现金价值或保单贷款风险。",
                "输入案例可能描述为不用看条款、没有风险、一定赔、退保没有损失或保障基金兜底。",
            ]
        )
    if risk_set & {"诱导投保"} or "停售限额" in facet_set:
        templates.extend(
            [
                "输入案例可能描述为停售、限时、名额有限、活动截止、内部渠道、最后一批或催促客户马上购买。",
            ]
        )
    if risk_set & {"电销违规", "回访违规"} or "渠道:电话回访" in fingerprint_set:
        templates.extend(
            [
                "输入案例可能描述为电话销售、客服来电、回访话术、录音不完整、阻碍回访或提前告知回访答案。",
            ]
        )
    if not expanded_tags and not templates and not phrases:
        return ""
    parts = [
        f"案例编号：{case.get('case_id', '')}",
        f"桥接风险标签：{'、'.join(expanded_tags)}",
        f"桥接场景：{'、'.join(facets)}",
        f"桥接指纹：{'、'.join(fingerprints)}",
        f"可匹配输入问法：{'；'.join(list(dict.fromkeys([*templates, *scenarios]))[:24])}",
        f"可匹配关键词：{'、'.join(list(dict.fromkeys(phrases))[:80])}",
    ]
    return "\n".join(part for part in parts if normalize_space(part))


def build_case_fact_profile_text(case: dict, raw_text: str, structured_text: str, profile: dict | None = None) -> str:
    if profile:
        profile_parts = [
            f"案例编号：{profile.get('case_id', case.get('case_id', ''))}",
            f"原始文件：{profile.get('file_id', case.get('file_id', ''))}",
            f"事实风险标签：{'、'.join(profile.get('risks', []))}",
            f"事实场景：{'、'.join(profile.get('facets', []))}",
            f"事实指纹：{'、'.join(profile.get('fingerprints', []))}",
            f"关键触发词：{'、'.join(profile.get('trigger_words', [])[:80])}",
            f"可匹配营销表述：{'；'.join(case_scenario_templates(profile.get('risks', []), profile.get('facets', []), profile.get('fingerprints', [])))}"
            if ENABLE_FACT_SCENARIO_TEMPLATES
            else "",
            f"结构化违规行为：{profile.get('violation_behavior', '')}",
            f"原文违法事实：{'；'.join(profile.get('fact_lines', []))}",
            f"证据线索：{'；'.join(profile.get('evidence_lines', []))}",
            f"依据线索：{'；'.join(profile.get('law_lines', []))}",
            f"处罚内容：{profile.get('penalty_content', '')}",
        ]
        return "\n".join(part for part in profile_parts if normalize_space(part))

    base_text = "\n".join(part for part in [structured_text, raw_text] if normalize_space(part))
    if not normalize_space(base_text):
        return ""
    fact_lines = extract_fact_lines(base_text, limit=12)
    law_lines = extract_fact_lines(base_text, limit=4, required_hints=["违反", "行政处罚依据", "依据"])
    evidence_lines = extract_fact_lines(base_text, limit=3, required_hints=["证据", "事实确认书", "调查笔录", "录音"])
    fact_context = "\n".join(
        part
        for part in [
            normalize_space(case.get("violation_behavior", "")),
            normalize_space(case.get("case_summary", "")),
            *fact_lines,
            *evidence_lines,
        ]
        if normalize_space(part)
    )
    facets = extract_facets(fact_context)
    fingerprints = extract_fingerprints(fact_context)
    risks = augment_case_risk_tags(normalize_case_risk_tags(case), fact_context)
    trigger_words = []
    for risk in risks:
        trigger_words.extend([keyword for keyword in RISK_KEYWORDS.get(risk, []) if keyword_hit(fact_context, keyword)])
    for fingerprint in fingerprints:
        trigger_words.extend([keyword for keyword in FINGERPRINT_KEYWORDS.get(fingerprint, []) if keyword_hit(fact_context, keyword)])
    scenario_templates = case_scenario_templates(risks, facets, fingerprints) if ENABLE_FACT_SCENARIO_TEMPLATES else []

    profile_parts = [
        f"案例编号：{case.get('case_id', '')}",
        f"原始文件：{case.get('file_id', '')}",
        f"事实风险标签：{'、'.join(risks)}",
        f"事实场景：{'、'.join(facets)}",
        f"事实指纹：{'、'.join(fingerprints)}",
        f"关键触发词：{'、'.join(list(dict.fromkeys(trigger_words))[:80])}",
        f"可匹配营销表述：{'；'.join(scenario_templates)}" if scenario_templates else "",
        f"结构化违规行为：{case.get('violation_behavior', '')}",
        f"原文违法事实：{'；'.join(fact_lines)}",
        f"证据线索：{'；'.join(evidence_lines)}",
        f"依据线索：{'；'.join(law_lines)}",
        f"处罚内容：{case.get('penalty_content', '')}",
    ]
    return "\n".join(part for part in profile_parts if normalize_space(part))


def build_case_fact_unit_texts(case: dict, profile: dict | None, fallback_text: str) -> list[str]:
    case_id = normalize_space(case.get("case_id", ""))
    if profile:
        risks = profile.get("risks", []) or normalize_case_risk_tags(case)
        facets = profile.get("facets", []) or []
        fingerprints = profile.get("fingerprints", []) or []
        trigger_words = profile.get("trigger_words", []) or []
        fact_lines = profile.get("fact_lines", []) or []
        evidence_lines = profile.get("evidence_lines", []) or []
    else:
        risks = augment_case_risk_tags(normalize_case_risk_tags(case), fallback_text)
        facets = extract_facets(fallback_text)
        fingerprints = extract_fingerprints(fallback_text)
        trigger_words = []
        for risk in risks:
            trigger_words.extend([keyword for keyword in RISK_KEYWORDS.get(risk, []) if keyword_hit(fallback_text, keyword)])
        fact_lines = extract_fact_lines(fallback_text, limit=FACT_UNIT_MAX_PER_CASE)
        evidence_lines = []
    unit_lines = []
    seen = set()
    for line in [*fact_lines, *evidence_lines]:
        line = normalize_space(line)
        if len(line) < 12 or line in seen:
            continue
        seen.add(line)
        local_facets = extract_facets(line)
        local_fingerprints = extract_fingerprints(line)
        local_risks = augment_case_risk_tags(list(risks), line)
        parts = [
            f"案例编号：{case_id}",
            f"事实风险标签：{'、'.join(local_risks[:10])}",
            f"事实场景：{'、'.join(list(dict.fromkeys([*local_facets, *facets]))[:10])}",
            f"事实指纹：{'、'.join(list(dict.fromkeys([*local_fingerprints, *fingerprints]))[:10])}",
            f"事实触发词：{'、'.join(list(dict.fromkeys(trigger_words))[:35])}",
            f"违法事实单元：{line}",
        ]
        unit_lines.append("\n".join(part for part in parts if normalize_space(part)))
        if len(unit_lines) >= FACT_UNIT_MAX_PER_CASE:
            break
    return unit_lines


def case_scenario_templates(risks: list[str], facets: list[str], fingerprints: list[str]) -> list[str]:
    risk_set = expanded_risks(risks) | set(risks)
    fingerprint_set = set(fingerprints)
    facet_set = set(facets)
    templates = []
    if risk_set & {"合同外利益", "赠送利益", "回扣返佣"}:
        templates.extend(
            [
                "投保或续保时赠送体检卡、购物卡、加油卡、洗车券、保养服务、电子产品、抽奖礼品等合同外利益。",
                "通过返现、返佣、保费折扣、预交保费优惠、微信转账等方式变相给予保险费回扣。",
            ]
        )
    if risk_set & {"承诺收益", "保证收益", "夸大收益", "虚构收益率", "销售误导"}:
        templates.extend(
            [
                "将保险包装成银行存款、储蓄计划、理财产品，宣传保本保息、本金安全、固定收益、到期返本。",
                "用单利、复利、年化收益、分红实现率、结算利率、历史收益演示暗示未来收益确定。",
            ]
        )
    if risk_set & {"隐瞒重要信息", "弱化风险提示"}:
        templates.extend(
            [
                "淡化或隐瞒免责条款、等待期、免赔期、退保损失、费用扣除、现金价值、保单贷款利息等重要信息。",
                "暗示一定赔付、保障不受影响、退保没有损失、风险很低或不用看条款。",
            ]
        )
    if risk_set & {"产品说明会违规", "培训材料违规"} or fingerprint_set & {"渠道:产品说明会", "渠道:培训材料"}:
        templates.extend(
            [
                "产品说明会、产说会、讲座、酒会、培训课件、展业册、销售手册中使用误导性宣传材料或话术。",
                "现场签单、讲师宣讲、内部培训时使用保本、返本、复利滚存、收益比较、礼品赠送等表述。",
            ]
        )
    if risk_set & {"电销违规", "回访违规"} or fingerprint_set & {"渠道:电话回访"}:
        templates.extend(
            [
                "电话销售或客服回访中错误解释保险责任、虚假宣传政策和产品价格、诱导客户回答回访问题。",
                "冒充银行或平台客服，以免费权益激活、VIP权益领取、保单确认等名义诱导投保。",
            ]
        )
    if risk_set & {"不当比较", "贬低竞品", "绝对化表述"}:
        templates.extend(
            [
                "与银行存款、理财、余额宝、大额存单、社保或其他保险公司作片面比较。",
                "使用最好、唯一、第一、百分百、最安全、最长、最广等绝对化或贬低竞品表述。",
            ]
        )
    if risk_set & {"诱导投保"}:
        templates.append("使用限时、名额有限、停售、最后一批、内部渠道、专属福利等紧迫性话术诱导投保。")
    if risk_set & {"避债避税"} or "动作:避债避税" in fingerprint_set:
        templates.append("宣传保险可以避债避税、资产隔离、债务隔离、财富传承、规避离婚分割或遗产税。")
    if "产品:车险服务" in fingerprint_set or "车险服务利益" in facet_set:
        templates.append("车险续保、4S店、商业险场景下赠送洗车、保养、加油卡、维修理赔服务或返还保费。")
    if "产品:重疾医疗" in fingerprint_set or "健康重疾医疗" in facet_set:
        templates.append("重疾险、医疗险宣传确诊即赔、全部报销、进口药自费药全赔、私人医生、VIP病房、医疗直付。")
    if "动作:保单贷款" in fingerprint_set:
        templates.append("宣传保单贷款、质押贷款、现金价值随时可贷且不影响保障和分红，但未说明贷款利息与风险。")
    return list(dict.fromkeys(templates))[:10]


def extract_fact_lines(text: str, limit: int = 10, required_hints: list[str] | None = None) -> list[str]:
    required_hints = required_hints or []
    candidates = []
    seen = set()
    for sentence in split_fact_sentences(text):
        line = normalize_space(sentence)
        if len(line) < 10 or line in seen:
            continue
        seen.add(line)
        if any(hint in line for hint in LOW_VALUE_FACT_HINTS) and not any(hint in line for hint in ["违法", "违规", "欺骗", "误导"]):
            continue
        if required_hints and not any(hint in line for hint in required_hints):
            continue
        score = fact_line_score(line)
        if score <= 0:
            continue
        candidates.append((score, len(line), line[:360]))
    candidates.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    return [line for _, _, line in candidates[:limit]]


def split_fact_sentences(text: str) -> list[str]:
    text = text.replace("\r", "\n")
    rough_parts = []
    for raw_line in text.splitlines():
        raw_line = normalize_space(raw_line)
        if not raw_line:
            continue
        enumerated_parts = re.split(r"(?=(?:[（(][一二三四五六七八九十]+[）)]|[一二三四五六七八九十]+、|[0-9]+[、.．]))", raw_line)
        for enumerated_part in enumerated_parts:
            rough_parts.extend(part for part in re.split(r"(?<=[。；;])", enumerated_part) if normalize_space(part))
    result = []
    for part in rough_parts:
        part = normalize_space(part)
        if len(part) <= 360:
            result.append(part)
            continue
        clauses = [normalize_space(item) for item in re.split(r"[。；;]", part) if normalize_space(item)]
        if clauses:
            result.extend(clauses)
        else:
            result.extend(part[idx : idx + 260] for idx in range(0, len(part), 260))
    return result


def fact_line_score(line: str) -> int:
    score = 0
    for hint in FACT_PROFILE_HINTS:
        if hint in line:
            score += 4
    for keywords in RISK_KEYWORDS.values():
        for keyword in keywords:
            if keyword_hit(line, keyword):
                score += 1
    for keywords in FINGERPRINT_KEYWORDS.values():
        for keyword in keywords:
            if keyword_hit(line, keyword):
                score += 1
    if "保险法" in line or "管理规定" in line or "监管办法" in line:
        score += 2
    if "处罚" in line and ("罚款" in line or "警告" in line):
        score += 1
    return score


def risk_profile_phrases(tags: list[str], base_text: str, base_facets: list[str], base_fingerprints: list[str]) -> list[str]:
    phrases = []
    for tag in tags:
        observed = []
        for keyword in [*RISK_KEYWORDS.get(tag, []), *RISK_PROFILE_EXPANSIONS.get(tag, [])]:
            if keyword_hit(base_text, keyword):
                observed.append(keyword)
        if observed:
            phrases.extend(observed)
        else:
            phrases.extend(RISK_KEYWORDS.get(tag, [])[:3])

    fingerprint_phrase_map = {
        "产品:银行储蓄": ["银行保险", "银行存款", "储蓄计划", "客户经理", "理财经理", "定期存款"],
        "产品:分红年金": ["年金", "分红", "万能账户", "生存金", "复利滚存", "终身领取"],
        "产品:重疾医疗": ["重疾", "医疗险", "百万医疗", "住院报销", "确诊即赔", "进口药自费药"],
        "产品:车险服务": ["车险", "商业险", "续保", "洗车", "保养", "加油卡", "4S店"],
        "产品:少儿教育": ["少儿", "教育金", "成长计划", "上大学"],
        "渠道:产品说明会": ["产品说明会", "产说会", "现场签单", "课件", "讲师现场"],
        "渠道:培训材料": ["培训课件", "培训资料", "话术教材", "销售手册", "新人班"],
        "渠道:电话回访": ["电话销售", "电销话术", "回访不实", "阻碍回访", "电话录音"],
        "渠道:直播线上": ["直播间", "线上活动", "下单送", "主播宣传"],
        "动作:返本返还": ["返本", "全额返还保费", "到期返还", "交完就返本", "一分钱没花"],
        "动作:收益承诺": ["保本保息", "固定收益", "保证收益", "本金安全", "锁定利率"],
        "动作:收益演示": ["收益率", "利益演示", "分红实现率", "结算利率", "高档红利"],
        "动作:礼品赠送": ["赠送礼品", "体检卡", "体检套餐", "购物卡", "抽奖", "合同外利益"],
        "动作:车险返利": ["返佣", "回扣", "返现", "保费折扣", "商业险保费优惠", "微信转账"],
        "动作:重要信息隐瞒": ["免责条款", "等待期", "免赔期", "退保损失", "费用扣除", "未完整告知"],
        "动作:保单贷款": ["保单贷款", "贷款利息", "现金价值", "质押贷款", "保障不受影响"],
        "动作:不当比较": ["比银行划算", "比理财高", "其他公司", "竞品比较"],
        "动作:绝对化": ["最好", "唯一", "第一", "百分百", "最安全"],
        "动作:限时诱导": ["限时", "名额有限", "抓紧购买", "截止", "内部渠道"],
        "动作:避债避税": ["避债", "避税", "资产隔离", "债务隔离", "财富传承"],
        "动作:公司背书": ["国家政策", "行业龙头", "保障基金", "监管背书", "偿付能力"],
    }
    for fingerprint in base_fingerprints:
        phrases.extend(fingerprint_phrase_map.get(fingerprint, []))

    if "银行储蓄渠道" in base_facets:
        phrases.extend(["银行", "存款", "银保渠道", "理财经理"])
    if "责任免责风险" in base_facets:
        phrases.extend(["责任免除", "风险提示", "退保损失", "等待期"])
    return list(dict.fromkeys(phrases))


def competition_index_row(case: dict, chunk_index: int, text: str, evidence_hint: str, source_type: str) -> dict[str, Any]:
    case_id = normalize_space(case.get("case_id", ""))
    risk_tags = augment_case_risk_tags(
        normalize_case_risk_tags(case),
        " ".join(
            normalize_space(value)
            for value in [
                case.get("violation_behavior", ""),
                case.get("case_summary", ""),
                case.get("penalty_content", ""),
                text,
            ]
            if normalize_space(value)
        ),
    )
    tag_text = "、".join(risk_tags)
    title = normalize_space(f"{case_id}｜{risk_tags[0] if risk_tags else '其他'}｜{case.get('party_name', '')}")[:160]
    index_text = " ".join(
        normalize_space(value)
        for value in [
            title,
            tag_text,
            case.get("institution_type", ""),
            case.get("party_name", ""),
            case.get("regulator", ""),
            case.get("penalty_doc_no", ""),
            case.get("violation_behavior", ""),
            case.get("case_summary", ""),
            text,
        ]
        if normalize_space(value)
    )
    facets = extract_facets(index_text)
    fingerprints = extract_fingerprints(index_text)
    return {
        "chunk_id": f"{case_id}-{source_type}-{chunk_index}",
        "case_id": case_id,
        "chunk_index": chunk_index,
        "text": normalize_space(text),
        "evidence_hint": evidence_hint,
        "source_type": source_type,
        "external_id": case_id,
        "title": title,
        "organization": normalize_space(case.get("party_name", "")),
        "regulator": normalize_space(case.get("regulator", "")),
        "region": "",
        "decision_date": "",
        "violation_type": tag_text or "其他",
        "tags": tag_text or "其他",
        "penalty_amount": None,
        "penalty_action": normalize_space(case.get("penalty_content", "")),
        "law_basis": normalize_space(case.get("penalty_doc_no", "")),
        "related_case_ids": "",
        "index_text": index_text,
        "facets": facets,
        "fingerprints": fingerprints,
        "marketing_relevance_score": float(case.get("marketing_relevance_score", 0) or 0),
        "violation_behavior_length": float(len(normalize_space(case.get("violation_behavior", "")))),
    }


def case_quality_boost(row: dict[str, Any]) -> float:
    if SCORE_CASE_QUALITY_MAX <= 0:
        return 0.0
    marketing_score = float(row.get("marketing_relevance_score", 0.0) or 0.0)
    marketing_norm = max(0.0, min(1.0, (marketing_score - 8.0) / 2.0))
    fact_len = float(row.get("violation_behavior_length", 0.0) or 0.0)
    length_norm = max(0.0, min(1.0, fact_len / 240.0))
    quality = 0.62 * marketing_norm + 0.38 * length_norm
    return round(SCORE_CASE_QUALITY_MAX * quality, 4)


def augment_case_risk_tags(base_tags: list[str], text: str) -> list[str]:
    tags = list(dict.fromkeys(base_tags))
    text = normalize_space(text)
    if not text:
        return tags
    for tag, keywords in RISK_KEYWORDS.items():
        hits = sum(1 for keyword in keywords if keyword_hit(text, keyword))
        if hits >= 2 or (hits >= 1 and tag in text):
            tags.append(tag)
    if "销售误导行为认定指引" in text:
        tags.extend(["销售误导", "欺骗投保人"])
    if "合同约定以外" in text or "保险费回扣" in text:
        tags.extend(["合同外利益", "回扣返佣"])
    return [tag for tag in dict.fromkeys(tags) if tag and tag != "其他"] or (tags[:1] if tags else ["其他"])


def build_sqlite_index_rows() -> list[dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT c.id AS chunk_id, c.case_id, c.chunk_index, c.text, c.evidence_hint,
                   ca.external_id, ca.title, ca.organization, ca.regulator, ca.region,
                   ca.decision_date, ca.violation_type, ca.tags, ca.penalty_amount,
                   ca.penalty_action, ca.law_basis, ca.related_case_ids
            FROM chunks c
            JOIN cases ca ON ca.id = c.case_id
            ORDER BY c.id
            """
        ).fetchall()
    dict_rows = []
    for row in rows:
        item = dict(row)
        item["source_type"] = "sqlite_chunk"
        item["index_text"] = " ".join(
            normalize_space(value)
            for value in [
                item.get("title"),
                item.get("violation_type"),
                item.get("tags"),
                item.get("penalty_action"),
                item.get("law_basis"),
                item.get("text"),
            ]
            if normalize_space(value)
        )
        dict_rows.append(item)
    return dict_rows


def build_competition_recall_path(
    base_score: float,
    embedding_score: float,
    bm25_score: float,
    tag_boost: float,
    phrase_boost: float,
    facet_boost: float,
    fingerprint_boost: float,
    source_boost: float,
    prior_boost: float,
    neighbor_boost: float,
    case_profile_boost: float,
    sprawl_penalty: float,
    overlap: set[str],
    source_type: str,
    neighbor_reasons: list[dict] | None = None,
) -> list[dict]:
    neighbor_reasons = neighbor_reasons or []
    neighbor_detail = "无相似标注样本案例加权。"
    if neighbor_reasons:
        top = neighbor_reasons[0]
        neighbor_detail = f"相似标注样本 {top.get('query_id', '')}，相似度 {top.get('similarity', 0)}，相关性 {top.get('relevance', '')}。"
    return [
        {
            "component": "竞赛本地索引",
            "step": "缓存向量召回",
            "detail": "对 500 条金选案例的结构化字段、原始处罚文书片段和训练案例画像建立一次性字符 ngram TF-IDF 索引。",
            "score": round(base_score, 4),
        },
        {
            "component": "语义向量召回",
            "step": "Embedding相似度",
            "detail": f"使用 {REMOTE_EMBEDDING_MODEL if ENABLE_REMOTE_EMBEDDING else EMBEDDING_MODEL_NAME} 对 query 与案例画像/原文片段计算语义相似度。",
            "score": round(embedding_score, 4),
        },
        {
            "component": "BM25关键词召回",
            "step": "短语/字符片段匹配",
            "detail": "对 query 与案例画像/原文片段的关键词、风险短语和中文字符片段计算 BM25 分数。",
            "score": round(bm25_score, 4),
        },
        {
            "component": "多源证据",
            "step": "来源加权",
            "detail": f"当前最佳证据来源：{source_type or '未知'}。",
            "score": round(source_boost, 4),
        },
        {
            "component": "风险标签归一化",
            "step": "标签增强",
            "detail": f"命中同类或近义风险标签：{'、'.join(sorted(overlap)) or '无'}。",
            "score": round(tag_boost, 4),
        },
        {
            "component": "场景画像匹配",
            "step": "产品/渠道/话术场景增强",
            "detail": "匹配银行储蓄、车险服务、产品说明会、培训课件、停售限额、养老年金等通用业务画像。",
            "score": round(facet_boost, 4),
        },
        {
            "component": "案件指纹匹配",
            "step": "产品-渠道-违法动作细粒度重排",
            "detail": "匹配产品类型、营销渠道、利益形态、返本收益、保单贷款、电话回访等细粒度案件指纹。",
            "score": round(fingerprint_boost, 4),
        },
        {
            "component": "风险类型案例先验",
            "step": "风险代表案例加权",
            "detail": "根据已标注样本中风险类型与相关案例的统计关系，对代表案例补充排序信号。",
            "score": round(prior_boost, 4),
        },
        {
            "component": "相似样本案例近邻",
            "step": "近邻 query-case 重排",
            "detail": neighbor_detail,
            "score": round(neighbor_boost, 4),
        },
        {
            "component": "训练案例查询画像",
            "step": "case-profile 相似度",
            "detail": "将 train180 中同一 case_id 的标注 query 聚合成案例查询画像，再与当前 query 做字符 ngram 相似度匹配。",
            "score": round(case_profile_boost, 4),
        },
        {
            "component": "标签膨胀校正",
            "step": "多标签泛化案例降权",
            "detail": "对自动补出大量风险标签、容易覆盖过宽的案例做轻微惩罚，避免挤掉更精确案例。",
            "score": -round(sprawl_penalty, 4),
        },
        {
            "component": "营销话术短语",
            "step": "关键短语增强",
            "detail": "对保本保息、赠送利益、弱化免责等营销违规短语进行额外加权。",
            "score": round(phrase_boost, 4),
        },
    ]


def phrase_overlap_score(query_text: str, match: dict) -> float:
    query_text = normalize_space(query_text)
    evidence_text = " ".join(e.get("text", "") for e in match.get("evidence", [])[:2])
    case_text = " ".join([match.get("title", ""), match.get("violation_type", ""), evidence_text])
    tokens = query_tokens(query_text)
    if not tokens:
        return 0.0
    overlap = sum(1 for token in tokens if token in case_text)
    return round(min(0.22, overlap / max(8, len(tokens)) * 0.22), 4)


def phrase_overlap_score_from_text(tokens: list[str], case_text: str) -> float:
    if not tokens:
        return 0.0
    overlap = sum(1 for token in tokens if token in case_text)
    return round(min(0.22, overlap / max(8, len(tokens)) * 0.22), 4)


def query_tokens(text: str) -> list[str]:
    text = normalize_space(text)
    tokens = []
    for kw_list in RISK_KEYWORDS.values():
        for kw in kw_list:
            if keyword_hit(text, kw):
                tokens.append(kw)
    for kw_list in FACET_KEYWORDS.values():
        for kw in kw_list:
            if keyword_hit(text, kw):
                tokens.append(kw)
    for kw_list in FINGERPRINT_KEYWORDS.values():
        for kw in kw_list:
            if keyword_hit(text, kw):
                tokens.append(kw)
    for part in split_description(text):
        if len(part) >= 4:
            tokens.append(part)
    return list(dict.fromkeys(tokens))[:30]


def query_expansion_score_enabled(expansion_text: str, channel: str) -> bool:
    if not ENABLE_QUERY_EXPANSION_RETRIEVAL or not normalize_space(expansion_text):
        return False
    weights = {
        "tfidf": SCORE_QUERY_EXPANSION_TFIDF_WEIGHT,
        "embedding": SCORE_QUERY_EXPANSION_EMBEDDING_WEIGHT,
        "bm25": SCORE_QUERY_EXPANSION_BM25_WEIGHT,
    }
    return weights.get(channel, 0.0) > 0


def build_query_expansion_text(
    query_text: str,
    risk_names: list[str],
    query_facets: list[str] | None = None,
    query_fingerprints: list[str] | None = None,
) -> str:
    if not ENABLE_QUERY_EXPANSION_RETRIEVAL:
        return ""
    query_text = normalize_space(query_text)
    query_facets = query_facets if query_facets is not None else extract_facets(query_text)
    query_fingerprints = query_fingerprints if query_fingerprints is not None else extract_fingerprints(query_text)
    risk_set = sorted(expanded_risks(risk_names) | {canonical_risk(risk) for risk in risk_names if normalize_space(risk)})
    terms = []
    terms.extend(query_tokens(query_text)[:18])
    terms.extend(risk_set[:8])
    terms.extend(query_facets[:8])
    terms.extend(query_fingerprints[:8])
    regulatory_phrases = []
    for risk in risk_set[:8]:
        regulatory_phrases.extend(QUERY_RISK_EXPANSIONS.get(risk, []))
        regulatory_phrases.extend(RISK_PROFILE_EXPANSIONS.get(risk, [])[:8])
    for fingerprint in query_fingerprints[:10]:
        regulatory_phrases.extend(QUERY_FINGERPRINT_EXPANSIONS.get(fingerprint, []))
    for facet in query_facets[:8]:
        regulatory_phrases.extend(FACET_KEYWORDS.get(facet, [])[:6])
    terms = list(dict.fromkeys(normalize_space(item) for item in terms if normalize_space(item)))
    regulatory_phrases = list(dict.fromkeys(normalize_space(item) for item in regulatory_phrases if normalize_space(item)))
    if not terms and not regulatory_phrases:
        return ""
    parts = [
        f"话术关键词：{'、'.join(terms[:60])}",
        f"监管风险类型：{'、'.join(risk_set[:10])}" if risk_set else "",
        f"监管事实改写：{'；'.join(regulatory_phrases[:45])}" if regulatory_phrases else "",
        "处罚案例检索线索：违法违规事实、销售宣传、保险营销、欺骗投保人、销售误导、合同外利益、风险提示",
    ]
    return "\n".join(part for part in parts if normalize_space(part))[:1600]


def build_reason(query_text: str, match: dict, risk_names: list[str]) -> str:
    risks = "、".join(risk_names or match.get("tags", [])[:2] or ["相关营销违规"])
    triggers = []
    for risk in risk_names:
        triggers.extend([kw for kw in RISK_KEYWORDS.get(risk, []) if keyword_hit(query_text, kw)])
    trigger_text = "、".join(list(dict.fromkeys(triggers))[:4]) or normalize_space(query_text)[:24]
    case_tags = "、".join(match.get("matched_risk_tags") or match.get("tags", [])[:3])
    return f"查询中的“{trigger_text}”与案例 {match.get('external_id')} 的“{case_tags or risks}”处罚事实相近，均指向{risks}风险。"


def build_suggestion(risk_names: list[str]) -> str:
    suggestions = [SUGGESTION_TEMPLATES[risk] for risk in risk_names if risk in SUGGESTION_TEMPLATES]
    if not suggestions:
        suggestions = ["删除可能引发误解或诱导投保的表述，补充保险责任、除外责任、费用、退保损失和收益不确定性提示。"]
    return "；".join(dict.fromkeys(suggestions[:3]))


def evaluation_queries(data_dir: str | Path = DEFAULT_COMPETITION_DIR, dataset: str = "train") -> tuple[str, list[dict]]:
    paths = data_paths(data_dir)
    dataset = normalize_space(dataset or "train").lower()
    train_rows = read_jsonl(paths["train"])
    split_at = max(1, min(TRAIN_VALIDATION_SPLIT_COUNT, len(train_rows)))
    if dataset in {"validation", "valid", "test", "test_queries"}:
        return "validation", read_jsonl(paths["test_alt"])
    if dataset in {"train180", "train_180", "split_train"}:
        return "train180", train_rows[:split_at]
    if dataset in {"valid120", "validation120", "valid_120", "split_valid", "split_validation"}:
        return "valid120", train_rows[split_at:]
    if dataset in {"train180_kfold", "train_180_kfold", "split_train_kfold"}:
        return "train180_kfold", train_rows[:split_at]
    if dataset in {"train_kfold", "kfold", "fold", "train_5fold"}:
        return "train_kfold", train_rows
    if dataset in {"train_case_holdout", "case_holdout", "case_cv", "generalization"}:
        return "train_case_holdout", train_rows
    if dataset in {"train_cv", "cv", "cross_validation"}:
        return "train_cv", train_rows
    if dataset in {"train", "training"}:
        return "train", train_rows
    if dataset in {"all", "combined"}:
        return "all", train_rows + read_jsonl(paths["test_alt"])
    return "train", train_rows


def split_validation_query_ids(data_dir: str | Path = DEFAULT_COMPETITION_DIR) -> set[str]:
    dataset_name, queries = evaluation_queries(data_dir, "valid120")
    return {
        normalize_space(query.get("query_id") or query.get("question_id") or "")
        for query in queries
        if normalize_space(query.get("query_id") or query.get("question_id") or "")
    }


def evaluate_training_set(
    data_dir: str | Path = DEFAULT_COMPETITION_DIR,
    top_k: int = 5,
    limit: int = 0,
    dataset: str = "train",
    write_latest: bool = True,
) -> dict:
    paths = data_paths(data_dir)
    dataset_name, queries = evaluation_queries(paths["root"], dataset)
    if limit:
        queries = queries[:limit]
    total = len(queries)
    fold_exclusions = query_fold_exclusions(queries, TRAIN_EVAL_FOLDS) if dataset_name in {"train_kfold", "train180_kfold"} else {}
    split_validation_exclusions = split_validation_query_ids(paths["root"]) if dataset_name in {"train180", "train180_kfold", "valid120"} else set()
    recall_hits = {1: 0, 3: 0, 5: 0, 10: 0}
    strong_recall_hits = {1: 0, 3: 0, 5: 0, 10: 0}
    weighted_recall_sum = {1: 0.0, 3: 0.0, 5: 0.0, 10: 0.0}
    ndcg_sum = {3: 0.0, 5: 0.0, 10: 0.0}
    joint_hits = {1: 0, 3: 0, 5: 0, 10: 0}
    reciprocal_sum = 0.0
    risk_hits = 0
    risk_precision_sum = 0.0
    risk_recall_sum = 0.0
    risk_f1_sum = 0.0
    risk_exact_hits = 0
    errors = []
    for query in queries:
        prior_scope = evaluation_prior_scope(dataset_name, query)
        relevant = query.get("relevant_cases", [])
        gold_ids = [item["case_id"] for item in relevant]
        exclude_query_id = query.get("query_id", "") if dataset_name in {"train_cv", "train_case_holdout"} else ""
        excluded_supervision = set(split_validation_exclusions)
        excluded_supervision.update(fold_exclusions.get(normalize_space(query.get("query_id", "")), set()))
        exclude_case_ids = set(gold_ids) if dataset_name == "train_case_holdout" else set()
        result = competition_search(
            query["query_text"],
            top_k=max(top_k, 10),
            data_dir=paths["root"],
            prior_scope=prior_scope,
            supervised_features=True,
            exclude_query_id=exclude_query_id,
            exclude_case_ids=exclude_case_ids,
            exclude_supervision_query_ids=excluded_supervision,
        )
        predicted_ids = [match["external_id"] for match in result["matches"]]
        strong_gold_ids = [item["case_id"] for item in relevant if item.get("relevance") == "strong"]
        relevance_map = {item["case_id"]: relevance_weight(item.get("relevance", "")) for item in relevant}
        rank = first_hit_rank(predicted_ids, gold_ids)
        strong_rank = first_hit_rank(predicted_ids, strong_gold_ids)
        for k in recall_hits:
            if rank and rank <= k:
                recall_hits[k] += 1
            if strong_rank and strong_rank <= k:
                strong_recall_hits[k] += 1
            weighted_recall_sum[k] += weighted_recall_at_k(predicted_ids, relevance_map, k)
        if rank:
            reciprocal_sum += 1.0 / rank
        for k in ndcg_sum:
            ndcg_sum[k] += ndcg_at_k(predicted_ids, relevance_map, k)

        expected_risks = parse_expected_risks(query.get("expected_risk_type", ""))
        predicted_risks = set(result["risk_types"])
        risk_eval = evaluate_risk_sets(expected_risks, predicted_risks)
        if risk_eval["hit"]:
            risk_hits += 1
        if risk_eval["exact"]:
            risk_exact_hits += 1
        risk_precision_sum += risk_eval["precision"]
        risk_recall_sum += risk_eval["recall"]
        risk_f1_sum += risk_eval["f1"]
        for k in joint_hits:
            if rank and rank <= k and risk_eval["hit"]:
                joint_hits[k] += 1

        if not rank or rank > 3 or not risk_eval["hit"]:
            errors.append(
                {
                    "query_id": query.get("query_id"),
                    "query_text": query.get("query_text"),
                    "expected_risk_type": query.get("expected_risk_type"),
                    "predicted_risk_type": "；".join(result["risk_types"]),
                    "gold_cases": gold_ids,
                    "top_cases": [
                        {
                            "case_id": match["external_id"],
                            "score": match["score"],
                            "risk_tags": match.get("tags", []),
                            "reason": match.get("reason", ""),
                        }
                        for match in result["matches"][:5]
                    ],
                    "hit_rank": rank,
                    "strong_hit_rank": strong_rank,
                    "risk_precision": risk_eval["precision"],
                    "risk_recall": risk_eval["recall"],
                    "risk_f1": risk_eval["f1"],
                    "diagnosis": diagnose_error(rank, expected_risks, predicted_risks, result["matches"]),
                }
            )

    metrics = {
        "total": total,
        "recall_at_1": round(recall_hits[1] / total, 4) if total else 0,
        "recall_at_3": round(recall_hits[3] / total, 4) if total else 0,
        "recall_at_5": round(recall_hits[5] / total, 4) if total else 0,
        "recall_at_10": round(recall_hits[10] / total, 4) if total else 0,
        "strong_recall_at_1": round(strong_recall_hits[1] / total, 4) if total else 0,
        "strong_recall_at_3": round(strong_recall_hits[3] / total, 4) if total else 0,
        "strong_recall_at_5": round(strong_recall_hits[5] / total, 4) if total else 0,
        "strong_recall_at_10": round(strong_recall_hits[10] / total, 4) if total else 0,
        "weighted_recall_at_1": round(weighted_recall_sum[1] / total, 4) if total else 0,
        "weighted_recall_at_3": round(weighted_recall_sum[3] / total, 4) if total else 0,
        "weighted_recall_at_5": round(weighted_recall_sum[5] / total, 4) if total else 0,
        "weighted_recall_at_10": round(weighted_recall_sum[10] / total, 4) if total else 0,
        "ndcg_at_3": round(ndcg_sum[3] / total, 4) if total else 0,
        "ndcg_at_5": round(ndcg_sum[5] / total, 4) if total else 0,
        "ndcg_at_10": round(ndcg_sum[10] / total, 4) if total else 0,
        "mrr": round(reciprocal_sum / total, 4) if total else 0,
        "risk_type_accuracy": round(risk_hits / total, 4) if total else 0,
        "risk_precision": round(risk_precision_sum / total, 4) if total else 0,
        "risk_recall": round(risk_recall_sum / total, 4) if total else 0,
        "risk_f1": round(risk_f1_sum / total, 4) if total else 0,
        "risk_exact_match": round(risk_exact_hits / total, 4) if total else 0,
        "joint_at_1": round(joint_hits[1] / total, 4) if total else 0,
        "joint_at_3": round(joint_hits[3] / total, 4) if total else 0,
        "joint_at_5": round(joint_hits[5] / total, 4) if total else 0,
        "joint_at_10": round(joint_hits[10] / total, 4) if total else 0,
        "top1_strong_accuracy": round(strong_recall_hits[1] / total, 4) if total else 0,
    }
    output = {
        "data_dir": str(paths["root"]),
        "dataset": dataset_name,
        "top_k": top_k,
        "metrics": metrics,
        "error_count": len(errors),
        "errors": errors[:80],
    }
    if write_latest:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "competition_evaluation_latest.json").write_text(
            json.dumps(output, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return output


def sealed_test_queries(data_dir: str | Path = DEFAULT_COMPETITION_DIR) -> list[dict]:
    paths = data_paths(data_dir)
    questions = read_jsonl(paths["test"])
    if not questions and paths["test_alt"].exists():
        questions = read_jsonl(paths["test_alt"])
    labels = read_jsonl(paths["labels"]) if paths["labels"].exists() else []
    gold_by_id = {
        normalize_space(row.get("question_id") or row.get("query_id") or ""): row.get("gold_answer", {})
        for row in labels
    }
    rows = []
    for question in questions:
        query_id = normalize_space(question.get("question_id") or question.get("query_id") or "")
        gold = gold_by_id.get(query_id, {})
        rows.append(
            {
                "query_id": query_id,
                "query_text": question.get("query_text", ""),
                "expected_risk_type": "；".join(gold.get("expected_risk_types", []) or []),
                "relevant_cases": gold.get("relevant_cases", []) or [],
            }
        )
    return rows


def evaluate_sealed_test_set(
    data_dir: str | Path = DEFAULT_COMPETITION_DIR,
    top_k: int = 5,
    output_path: str | Path | None = None,
) -> dict:
    paths = data_paths(data_dir)
    queries = sealed_test_queries(paths["root"])
    total = len(queries)
    recall_hits = {1: 0, 3: 0, 5: 0, 10: 0}
    strong_recall_hits = {1: 0, 3: 0, 5: 0, 10: 0}
    weighted_recall_sum = {1: 0.0, 3: 0.0, 5: 0.0, 10: 0.0}
    ndcg_sum = {3: 0.0, 5: 0.0, 10: 0.0}
    joint_hits = {1: 0, 3: 0, 5: 0, 10: 0}
    reciprocal_sum = 0.0
    risk_hits = 0
    risk_precision_sum = 0.0
    risk_recall_sum = 0.0
    risk_f1_sum = 0.0
    risk_exact_hits = 0
    labeled_total = 0
    for query in queries:
        relevant = query.get("relevant_cases", [])
        gold_ids = [item["case_id"] for item in relevant]
        if gold_ids or query.get("expected_risk_type"):
            labeled_total += 1
        result = competition_search(
            query["query_text"],
            top_k=max(top_k, 10),
            data_dir=paths["root"],
            prior_scope="train",
            supervised_features=True,
            exclude_query_id="",
            exclude_case_ids=set(),
        )
        predicted_ids = [match["external_id"] for match in result["matches"]]
        strong_gold_ids = [item["case_id"] for item in relevant if item.get("relevance") == "strong"]
        relevance_map = {item["case_id"]: relevance_weight(item.get("relevance", "")) for item in relevant}
        rank = first_hit_rank(predicted_ids, gold_ids)
        strong_rank = first_hit_rank(predicted_ids, strong_gold_ids)
        for k in recall_hits:
            if rank and rank <= k:
                recall_hits[k] += 1
            if strong_rank and strong_rank <= k:
                strong_recall_hits[k] += 1
            weighted_recall_sum[k] += weighted_recall_at_k(predicted_ids, relevance_map, k)
        if rank:
            reciprocal_sum += 1.0 / rank
        for k in ndcg_sum:
            ndcg_sum[k] += ndcg_at_k(predicted_ids, relevance_map, k)

        expected_risks = parse_expected_risks(query.get("expected_risk_type", ""))
        predicted_risks = set(result["risk_types"])
        risk_eval = evaluate_risk_sets(expected_risks, predicted_risks)
        if risk_eval["hit"]:
            risk_hits += 1
        if risk_eval["exact"]:
            risk_exact_hits += 1
        risk_precision_sum += risk_eval["precision"]
        risk_recall_sum += risk_eval["recall"]
        risk_f1_sum += risk_eval["f1"]
        for k in joint_hits:
            if rank and rank <= k and risk_eval["hit"]:
                joint_hits[k] += 1

    metrics = {
        "total": total,
        "labeled_total": labeled_total,
        "recall_at_1": round(recall_hits[1] / total, 4) if total else 0,
        "recall_at_3": round(recall_hits[3] / total, 4) if total else 0,
        "recall_at_5": round(recall_hits[5] / total, 4) if total else 0,
        "recall_at_10": round(recall_hits[10] / total, 4) if total else 0,
        "strong_recall_at_1": round(strong_recall_hits[1] / total, 4) if total else 0,
        "strong_recall_at_3": round(strong_recall_hits[3] / total, 4) if total else 0,
        "strong_recall_at_5": round(strong_recall_hits[5] / total, 4) if total else 0,
        "strong_recall_at_10": round(strong_recall_hits[10] / total, 4) if total else 0,
        "weighted_recall_at_1": round(weighted_recall_sum[1] / total, 4) if total else 0,
        "weighted_recall_at_3": round(weighted_recall_sum[3] / total, 4) if total else 0,
        "weighted_recall_at_5": round(weighted_recall_sum[5] / total, 4) if total else 0,
        "weighted_recall_at_10": round(weighted_recall_sum[10] / total, 4) if total else 0,
        "ndcg_at_3": round(ndcg_sum[3] / total, 4) if total else 0,
        "ndcg_at_5": round(ndcg_sum[5] / total, 4) if total else 0,
        "ndcg_at_10": round(ndcg_sum[10] / total, 4) if total else 0,
        "mrr": round(reciprocal_sum / total, 4) if total else 0,
        "risk_type_accuracy": round(risk_hits / total, 4) if total else 0,
        "risk_precision": round(risk_precision_sum / total, 4) if total else 0,
        "risk_recall": round(risk_recall_sum / total, 4) if total else 0,
        "risk_f1": round(risk_f1_sum / total, 4) if total else 0,
        "risk_exact_match": round(risk_exact_hits / total, 4) if total else 0,
        "joint_at_1": round(joint_hits[1] / total, 4) if total else 0,
        "joint_at_3": round(joint_hits[3] / total, 4) if total else 0,
        "joint_at_5": round(joint_hits[5] / total, 4) if total else 0,
        "joint_at_10": round(joint_hits[10] / total, 4) if total else 0,
        "top1_strong_accuracy": round(strong_recall_hits[1] / total, 4) if total else 0,
    }
    output = {
        "data_dir": str(paths["root"]),
        "dataset": "sealed_test",
        "top_k": top_k,
        "metrics": metrics,
        "label_usage": "仅用于冻结版本后的聚合评估；不输出逐题答案、错误样本或召回明细。",
    }
    if output_path is None:
        output_path = OUTPUT_DIR / "sealed_test_evaluation_latest.json"
    output = output | {"output_path": str(output_path)}
    out = Path(output_path).expanduser()
    if not out.is_absolute():
        out = Path.cwd() / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def evaluation_prior_scope(dataset_name: str, query: dict) -> str:
    if dataset_name in {"train_cv", "train_kfold"}:
        return "train"
    if not USE_VALIDATION_LABELS_FOR_SUPERVISION:
        return "train"
    if dataset_name in {"train", "validation"}:
        return dataset_name
    query_id = normalize_space(query.get("query_id") or query.get("question_id") or "")
    if query_id.startswith("QT"):
        return "validation"
    if query_id.startswith("T"):
        return "train"
    return "mixed"


def query_fold_exclusions(queries: list[dict], folds: int = TRAIN_EVAL_FOLDS) -> dict[str, set[str]]:
    folds = max(2, folds)
    fold_to_ids: dict[int, set[str]] = defaultdict(set)
    for query in queries:
        query_id = normalize_space(query.get("query_id") or query.get("question_id") or "")
        if not query_id:
            continue
        digest = hashlib.sha256(query_id.encode("utf-8")).hexdigest()
        fold = int(digest[:8], 16) % folds
        fold_to_ids[fold].add(query_id)
    return {query_id: set(ids) for ids in fold_to_ids.values() for query_id in ids}


def parse_expected_risks(text: str) -> set[str]:
    parts = []
    for sep in ["/", "；", ";", "、", ",", "，"]:
        text = text.replace(sep, " ")
    for part in text.split():
        part = normalize_space(part)
        if part:
            parts.append(canonical_risk(part))
    return set(parts)


def relevance_weight(relevance: str) -> float:
    return {"strong": 1.0, "medium": 0.5, "weak": 0.2}.get(relevance, 0.5)


def weighted_recall_at_k(predicted_ids: list[str], relevance_map: dict[str, float], k: int) -> float:
    if not relevance_map:
        return 0.0
    max_gain = sum(relevance_map.values())
    hit_gain = sum(relevance_map.get(case_id, 0.0) for case_id in predicted_ids[:k])
    return min(1.0, hit_gain / max_gain) if max_gain else 0.0


def ndcg_at_k(predicted_ids: list[str], relevance_map: dict[str, float], k: int) -> float:
    if not relevance_map:
        return 0.0
    dcg = 0.0
    for idx, case_id in enumerate(predicted_ids[:k], start=1):
        gain = relevance_map.get(case_id, 0.0)
        if gain:
            dcg += gain / log2(idx + 1)
    ideal_gains = sorted(relevance_map.values(), reverse=True)[:k]
    idcg = sum(gain / log2(idx + 1) for idx, gain in enumerate(ideal_gains, start=1))
    return dcg / idcg if idcg else 0.0


def log2(value: int | float) -> float:
    import math

    return math.log2(value)


def evaluate_risk_sets(expected_risks: set[str], predicted_risks: set[str]) -> dict:
    expected_expanded = expanded_risks(list(expected_risks))
    predicted_expanded = expanded_risks(list(predicted_risks))
    if not expected_expanded:
        hit = bool(predicted_expanded)
        precision = 1.0 if hit else 0.0
        recall = 1.0 if hit else 0.0
        f1 = 1.0 if hit else 0.0
        exact = not expected_expanded and not predicted_expanded
    else:
        overlap = expected_expanded & predicted_expanded
        hit = bool(overlap)
        precision = len(overlap) / len(predicted_expanded) if predicted_expanded else 0.0
        recall = len(overlap) / len(expected_expanded) if expected_expanded else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        exact = expected_risks == predicted_risks
    return {
        "hit": hit,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "exact": exact,
    }


def first_hit_rank(predicted_ids: list[str], gold_ids: list[str]) -> int | None:
    gold = set(gold_ids)
    for idx, case_id in enumerate(predicted_ids, start=1):
        if case_id in gold:
            return idx
    return None


def diagnose_error(rank: int | None, expected_risks: set[str], predicted_risks: set[str], matches: list[dict]) -> str:
    if not rank:
        if not (expanded_risks(list(expected_risks)) & expanded_risks(list(predicted_risks))):
            return "风险类型识别偏离，导致同类案例召回不足。"
        return "同类风险识别正确，但相关案例未进入 Top10，需要增强文本召回或原文索引。"
    if rank > 3:
        return "相关案例已召回但排序靠后，需要提升标签增强或关键短语重排权重。"
    if not matches:
        return "案例库为空或未完成导入。"
    return "风险类型输出与训练标注不一致，需要补充同义标签归一化。"


def generate_submission(
    data_dir: str | Path = DEFAULT_COMPETITION_DIR,
    output_path: str | Path = DEFAULT_SUBMISSION_PATH,
    top_k: int = 3,
) -> dict:
    paths = data_paths(data_dir)
    questions = read_jsonl(paths["test"])
    if not questions and paths["test_alt"].exists():
        questions = read_jsonl(paths["test_alt"])
    output = Path(output_path).expanduser()
    if not output.is_absolute():
        output = Path.cwd() / output
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with output.open("w", encoding="utf-8") as fh:
        for question in questions:
            query_text = question.get("query_text", "")
            result = competition_search(query_text, top_k=top_k, data_dir=paths["root"], prior_scope="train")
            row = {
                "question_id": question.get("question_id") or question.get("query_id"),
                "risk_type": "；".join(result["risk_types"]),
                "retrieved_cases": [
                    {
                        "case_id": match["external_id"],
                        "rank": idx,
                        "reason": match.get("reason", ""),
                    }
                    for idx, match in enumerate(result["matches"][:top_k], start=1)
                ],
                "suggestion": result["suggestion"],
            }
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "output_path": str(output),
        "question_count": len(questions),
        "line_count": len(rows),
        "preview": rows[:5],
        "valid": validate_submission_rows(rows, len(questions)),
    }


def validate_submission_rows(rows: list[dict], expected_count: int) -> dict:
    issues = []
    if len(rows) != expected_count:
        issues.append(f"行数 {len(rows)} 与题目数 {expected_count} 不一致")
    for idx, row in enumerate(rows, start=1):
        if not row.get("question_id"):
            issues.append(f"第 {idx} 行缺少 question_id")
        if not row.get("risk_type"):
            issues.append(f"第 {idx} 行缺少 risk_type")
        retrieved = row.get("retrieved_cases") or []
        if not retrieved:
            issues.append(f"第 {idx} 行缺少 retrieved_cases")
        ranks = [item.get("rank") for item in retrieved]
        if ranks != list(range(1, len(ranks) + 1)):
            issues.append(f"第 {idx} 行 rank 不连续")
    return {"ok": not issues, "issues": issues[:20], "issue_count": len(issues)}


def extract_violation_behavior(content: str) -> str:
    """从案例正文中提取竞赛数据写入的“违规行为”段。"""
    text = str(content or "").strip()
    match = re.search(
        r"(?:^|\n)违规行为[：:]\s*(.*?)(?=\n(?:处罚内容|案例摘要|营销相关性)[：:]|$)",
        text,
        flags=re.DOTALL,
    )
    return normalize_space(match.group(1) if match else text)


def extract_case_summary(content: str) -> str:
    """从案例正文中提取竞赛数据写入的“案例摘要”段。"""
    text = str(content or "").strip()
    match = re.search(
        r"(?:^|\n)案例摘要[：:]\s*(.*?)(?=\n营销相关性[：:]|$)",
        text,
        flags=re.DOTALL,
    )
    return normalize_space(match.group(1) if match else "")


_AMOUNT_UNIT_TO_WAN = {"亿元": 10_000.0, "亿": 10_000.0, "万元": 1.0, "万": 1.0, "元": 0.0001}
_CASE_AMOUNT_PATTERN = re.compile(
    r"(?:涉及|累计|涉案|合计|共计)[^，。；;\n]{0,8}?(?:金额|费用|保费)?\s*"
    r"([0-9]+(?:\.[0-9]+)?)\s*(亿元|亿|万元|万|元)"
)
_PENALTY_AMOUNT_PATTERN = re.compile(
    r"(?:罚款|处罚款|处以罚款|并处罚款)[^0-9，。；;\n]{0,8}"
    r"([0-9]+(?:\.[0-9]+)?)\s*(亿元|亿|万元|万|元)"
)


def _amounts_to_wan(matches: list[tuple[str, str]]) -> float:
    return round(
        sum(float(amount) * _AMOUNT_UNIT_TO_WAN[unit] for amount, unit in matches),
        4,
    )


def extract_case_amount_wan(violation_behavior: str) -> float:
    """提取违规事实中的涉案/涉及金额，统一换算为万元。"""
    return _amounts_to_wan(_CASE_AMOUNT_PATTERN.findall(str(violation_behavior or "")))


def extract_penalty_amount_wan(penalty_action: str, stored_amount: object = None) -> float:
    """提取处罚内容中的罚款金额，统一换算为万元。"""
    parsed = _amounts_to_wan(_PENALTY_AMOUNT_PATTERN.findall(str(penalty_action or "")))
    if parsed > 0:
        return parsed
    try:
        return round(max(0.0, float(stored_amount or 0)), 4)
    except (TypeError, ValueError):
        return 0.0


def infer_case_region(region: str, regulator: str, organization: str) -> str:
    """优先使用入库地区，缺失时从监管机关或机构名称推断标准行政区。"""
    existing = normalize_space(region)
    if existing:
        return existing
    short = _province_of(normalize_space(regulator)) or _province_of(normalize_space(organization))
    if not short:
        return ""
    if short in {"北京", "上海", "天津", "重庆"}:
        return f"{short}市"
    autonomous_regions = {
        "内蒙古": "内蒙古自治区",
        "广西": "广西壮族自治区",
        "西藏": "西藏自治区",
        "宁夏": "宁夏回族自治区",
        "新疆": "新疆维吾尔自治区",
    }
    if short in autonomous_regions:
        return autonomous_regions[short]
    if short in {"香港", "澳门"}:
        return f"{short}特别行政区"
    if short == "台湾":
        return "台湾省"
    return f"{short}省"


def list_competition_cases(limit: int = 50, risk_tag: str = "", query: str = "", offset: int = 0) -> dict:
    limit = max(1, min(limit, 500))
    offset = max(0, offset)
    clauses = []
    params: list[Any] = []
    if risk_tag:
        clauses.append("(tags LIKE ? OR violation_type LIKE ?)")
        params.extend([f"%{risk_tag}%", f"%{risk_tag}%"])
    if query:
        clauses.append(
            "(external_id LIKE ? OR title LIKE ? OR content LIKE ? OR organization LIKE ? "
            "OR regulator LIKE ? OR region LIKE ? OR tags LIKE ? OR violation_type LIKE ? OR penalty_action LIKE ?)"
        )
        params.extend([f"%{query}%"] * 9)
    where = "WHERE " + " AND ".join(clauses) if clauses else ""
    with connect() as conn:
        total = conn.execute(
            f"SELECT COUNT(*) AS n FROM cases {where}",
            params,
        ).fetchone()["n"]
        rows = conn.execute(
            f"""
            SELECT external_id, title, organization, regulator, region, violation_type, tags,
                   penalty_amount, penalty_action, content, source_file
            FROM cases
            {where}
            ORDER BY external_id
            LIMIT ? OFFSET ?
            """,
            [*params, limit, offset],
        ).fetchall()
    items = []
    for row in rows:
        item = dict(row)
        content = item.pop("content", "")
        item["violation_behavior"] = extract_violation_behavior(content)
        item["case_summary"] = extract_case_summary(content) or normalize_space(item.get("title"))
        item["region"] = infer_case_region(item.get("region", ""), item.get("regulator", ""), item.get("organization", ""))
        item["case_amount_wan"] = extract_case_amount_wan(item["violation_behavior"])
        item["penalty_amount_wan"] = extract_penalty_amount_wan(
            item.get("penalty_action", ""),
            item.pop("penalty_amount", None),
        )
        items.append(item)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


def evaluation_error_summary(errors: list[dict]) -> list[dict]:
    counter = Counter(error.get("diagnosis", "未知") for error in errors)
    return [{"diagnosis": key, "count": value} for key, value in counter.most_common()]
