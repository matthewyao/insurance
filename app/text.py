from __future__ import annotations

import re
from typing import Iterable


RISK_LEXICON = {
    "销售误导": ["误导", "夸大收益", "承诺收益", "承诺固定收益", "固定收益", "隐瞒风险", "不实宣传", "代签名", "代签", "代客户签署"],
    "内控缺陷": ["内控", "管理不善", "审核不严", "制度缺失", "未尽职", "流程缺陷", "权限控制"],
    "虚假材料": ["虚假", "伪造", "不真实", "材料不实", "篡改", "编造"],
    "费用套取": ["套取", "虚列费用", "手续费", "佣金", "财务不真实", "账外"],
    "理赔违规": ["理赔", "拒赔", "拖延赔付", "赔案", "核赔", "定损"],
    "信息披露": ["信息披露", "告知", "披露不充分", "隐瞒", "提示说明", "未提示", "退保损失", "责任免除"],
    "客户信息": ["客户信息", "个人信息", "泄露", "授权", "隐私"],
    "反洗钱": ["反洗钱", "客户身份识别", "可疑交易", "尽职调查"],
    "数据报送": ["数据报送", "监管统计", "统计报表", "报表", "取数脚本", "数据质量", "补录"],
    "准备金管理": ["准备金", "精算", "未决赔案", "精算假设", "计提", "偿付能力"],
    "互联网营销": ["互联网", "投保页", "线上销售", "营销页面", "限时抢购", "返现", "默认勾选"],
    "回访双录": ["双录", "回访", "录音录像", "可回溯", "统一话术", "视频"],
    "偿付能力": ["偿付能力", "风险最低资本", "资产穿透", "关联交易金额", "季度报告"],
    "公司治理": ["公司治理", "关联交易", "董事会", "定价公允", "利益冲突", "治理程序"],
    "算法治理": ["算法", "模型", "自动核保", "自动定价", "自动决策", "差别化定价", "黑箱", "拒保原因", "模型偏差"],
    "消费者权益": ["消费者权益", "公平对待", "投诉", "申诉", "解释权", "拒保", "不合理", "差别化", "知情权"],
    "适当性管理": ["适当性", "风险承受能力", "适配", "不适配", "客户画像", "风险测评", "产品匹配"],
    "外包管理": ["外包", "第三方", "合作方", "委外", "外部服务商", "数据接口", "外包商"],
}


FIELD_ALIASES = {
    "external_id": ["external_id", "case_id", "id", "编号", "案例编号"],
    "title": ["title", "标题", "案件标题", "案例名称"],
    "decision_no": ["decision_no", "处罚决定书文号", "文号", "决定书编号"],
    "organization": ["organization", "机构", "处罚对象", "被处罚机构", "公司名称"],
    "regulator": ["regulator", "监管机关", "处罚机关", "发文机关"],
    "region": ["region", "地区", "省份", "城市"],
    "decision_date": ["decision_date", "日期", "处罚日期", "发文日期"],
    "violation_type": ["violation_type", "违规类型", "违法违规类型", "标签"],
    "tags": ["tags", "关键词", "风险标签", "关联标签"],
    "penalty_amount": ["penalty_amount", "罚款金额", "金额", "处罚金额"],
    "penalty_action": ["penalty_action", "处罚措施", "处罚结果", "行政处罚"],
    "law_basis": ["law_basis", "法规依据", "处罚依据", "违反条款", "法律依据"],
    "content": ["content", "正文", "处罚决定书文本", "全文", "文本", "内容"],
    "related_case_ids": ["related_case_ids", "关联案例", "相似案例", "关联案例编号"],
}


def normalize_space(text: object) -> str:
    if text is None:
        return ""
    value = str(text).replace("\u3000", " ")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def split_tags(value: str) -> list[str]:
    value = normalize_space(value)
    if not value:
        return []
    parts = re.split(r"[,，;；、/|]\s*", value)
    return sorted({p.strip() for p in parts if p.strip()})


def infer_risk_tags(text: str) -> list[str]:
    text = normalize_space(text)
    tags: list[str] = []
    for tag, keywords in RISK_LEXICON.items():
        if any(keyword in text for keyword in keywords):
            tags.append(tag)
    return tags


def normalize_record(record: dict, source_file: str = "") -> dict:
    lowered = {str(k).strip(): v for k, v in record.items()}
    normalized: dict[str, object] = {}
    for field, aliases in FIELD_ALIASES.items():
        for alias in aliases:
            if alias in lowered and normalize_space(lowered[alias]):
                normalized[field] = lowered[alias]
                break

    content = normalize_space(normalized.get("content"))
    title = normalize_space(normalized.get("title"))
    if not content:
        content = "。".join(normalize_space(v) for v in record.values() if normalize_space(v))
    if not title:
        title = content[:60] or "未命名处罚案例"

    violation_type = normalize_space(normalized.get("violation_type"))
    tags = split_tags(normalize_space(normalized.get("tags")))
    inferred = infer_risk_tags(" ".join([title, violation_type, content]))
    merged_tags = sorted(set(tags + inferred + split_tags(violation_type)))

    external_id = normalize_space(normalized.get("external_id"))
    if not external_id:
        external_id = f"{source_file}:{abs(hash(title + content))}"

    return {
        "external_id": external_id,
        "title": title,
        "decision_no": normalize_space(normalized.get("decision_no")),
        "organization": normalize_space(normalized.get("organization")),
        "regulator": normalize_space(normalized.get("regulator")),
        "region": normalize_space(normalized.get("region")),
        "decision_date": normalize_space(normalized.get("decision_date")),
        "violation_type": violation_type or "、".join(inferred[:2]),
        "tags": "、".join(merged_tags),
        "penalty_amount": parse_amount(normalized.get("penalty_amount")),
        "penalty_action": normalize_space(normalized.get("penalty_action")),
        "law_basis": normalize_space(normalized.get("law_basis")),
        "content": content,
        "related_case_ids": normalize_space(normalized.get("related_case_ids")),
        "source_file": source_file,
    }


def parse_amount(value: object) -> float | None:
    text = normalize_space(value)
    if not text:
        return None
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)", text.replace(",", ""))
    if not match:
        return None
    amount = float(match.group(1))
    if "万" in text:
        amount *= 10000
    return amount


def chunk_text(text: str, max_chars: int = 720, overlap: int = 80) -> list[str]:
    text = normalize_space(text)
    if not text:
        return []
    paragraphs = [p.strip() for p in re.split(r"(?<=[。！？；;])", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(current) + len(paragraph) <= max_chars:
            current += paragraph
            continue
        if current:
            chunks.append(current)
        if len(paragraph) <= max_chars:
            current = paragraph
        else:
            for i in range(0, len(paragraph), max_chars - overlap):
                part = paragraph[i : i + max_chars]
                if part:
                    chunks.append(part)
            current = ""
    if current:
        chunks.append(current)
    return chunks or [text[:max_chars]]


def unique_keep_order(values: Iterable[str]) -> list[str]:
    seen = set()
    result = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result
