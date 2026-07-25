from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .config import DATA_DIR


DASHBOARD_DATA_PATH = DATA_DIR / "insurance_penalties_2025.json"

_PROVINCE_SHORT_NAMES = {
    "北京市": "北京",
    "天津市": "天津",
    "上海市": "上海",
    "重庆市": "重庆",
    "河北省": "河北",
    "山西省": "山西",
    "辽宁省": "辽宁",
    "吉林省": "吉林",
    "黑龙江省": "黑龙江",
    "江苏省": "江苏",
    "浙江省": "浙江",
    "安徽省": "安徽",
    "福建省": "福建",
    "江西省": "江西",
    "山东省": "山东",
    "河南省": "河南",
    "湖北省": "湖北",
    "湖南省": "湖南",
    "广东省": "广东",
    "海南省": "海南",
    "四川省": "四川",
    "贵州省": "贵州",
    "云南省": "云南",
    "陕西省": "陕西",
    "甘肃省": "甘肃",
    "青海省": "青海",
    "台湾省": "台湾",
    "内蒙古自治区": "内蒙古",
    "广西壮族自治区": "广西",
    "西藏自治区": "西藏",
    "宁夏回族自治区": "宁夏",
    "新疆维吾尔自治区": "新疆",
    "香港特别行政区": "香港",
    "澳门特别行政区": "澳门",
}

_EXACT_DATE_RE = re.compile(r"^2025-(\d{2})-(\d{2})$")


def _text(value: object) -> str:
    return str(value or "").strip()


def _province_short(value: object) -> str:
    province = _text(value)
    return _PROVINCE_SHORT_NAMES.get(province, province)


def _amount_yuan(value: object) -> int:
    try:
        return max(0, int(round(float(value or 0))))
    except (TypeError, ValueError):
        return 0


def load_dashboard_source(path: Path = DASHBOARD_DATA_PATH) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise ValueError(f"风险预警数据源格式无效：{path}")
    return payload


def _normalize_records(records: list[dict]) -> list[dict]:
    normalized = []
    for raw in records:
        decision_date = _text(raw.get("decision_date"))
        if not decision_date.startswith("2025"):
            continue
        normalized.append(
            {
                "case_id": _text(raw.get("file_name")),
                "province": _province_short(raw.get("province")),
                "decision_date": decision_date,
                "organization": _text(raw.get("organization")),
                "amount_yuan": _amount_yuan(raw.get("amount_yuan")),
                "risk_type": _text(raw.get("risk_type")),
            }
        )
    return normalized


def _penalty_event_key(record: dict) -> tuple:
    # 同一罚款金额常因一个处罚同时命中多个风险标签而重复出现在 Excel 中。
    # 金额聚合时合并这些标签行，风险分布仍使用全部原始记录。
    return (
        record["case_id"],
        record["province"],
        record["decision_date"],
        record["organization"],
        record["amount_yuan"],
    )


def _month_bucket(decision_date: str) -> int | None:
    match = _EXACT_DATE_RE.match(decision_date)
    if not match:
        return None
    month = int(match.group(1))
    return month - 1 if 1 <= month <= 12 else None


def aggregate_dashboard_source(payload: dict) -> dict:
    records = _normalize_records(payload.get("records", []))
    if not records:
        raise ValueError("风险预警数据源中没有 2025 年记录")

    case_ids = {record["case_id"] for record in records if record["case_id"]}
    organizations = {record["organization"] for record in records if record["organization"]}
    risk_counts = Counter(record["risk_type"] for record in records if record["risk_type"])

    province_cases: dict[str, set[str]] = defaultdict(set)
    organization_cases: dict[str, set[str]] = defaultdict(set)
    case_records: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        if record["province"] and record["case_id"]:
            province_cases[record["province"]].add(record["case_id"])
        if record["organization"] and record["case_id"]:
            organization_cases[record["organization"]].add(record["case_id"])
        if record["case_id"]:
            case_records[record["case_id"]].append(record)

    penalty_events = {
        _penalty_event_key(record): record
        for record in records
        if record["amount_yuan"] > 0
    }
    province_amount_yuan: Counter[str] = Counter()
    case_amount_yuan: Counter[str] = Counter()
    for event in penalty_events.values():
        province_amount_yuan[event["province"]] += event["amount_yuan"]
        case_amount_yuan[event["case_id"]] += event["amount_yuan"]

    province_distribution = [
        {
            "province": province,
            "count": len(province_cases[province]),
            "amount_wan": round(province_amount_yuan[province] / 10_000, 2),
        }
        for province in province_cases
    ]
    province_distribution.sort(key=lambda item: (-item["count"], item["province"]))

    top_risk_tags = [
        {"target_id": risk_type, "n": count}
        for risk_type, count in risk_counts.most_common()
    ]
    top_organizations = [
        {"organization": organization, "count": len(linked_cases)}
        for organization, linked_cases in organization_cases.items()
    ]
    top_organizations.sort(key=lambda item: (-item["count"], item["organization"]))

    # 月度趋势只绘制有完整日期的记录。仅标年份的记录无法可靠归属月份，
    # 保留在全年总量统计中，并通过元数据向页面披露，避免“未标月”挤压纵轴。
    top_trend_risks = [name for name, _ in risk_counts.most_common(4)]
    trend_series_names = [*top_trend_risks, "其他类型"]
    trend_values = {name: [0] * 12 for name in trend_series_names}
    dated_record_count = 0
    for record in records:
        bucket = _month_bucket(record["decision_date"])
        if bucket is None:
            continue
        dated_record_count += 1
        series_name = (
            record["risk_type"]
            if record["risk_type"] in top_trend_risks
            else "其他类型"
        )
        trend_values[series_name][bucket] += 1

    penalty_trend = {
        "months": [f"{month}月" for month in range(1, 13)],
        "series": [
            {"name": name, "data": trend_values[name]}
            for name in trend_series_names
        ],
        "record_count": len(records),
        "plotted_record_count": dated_record_count,
        "dated_record_count": dated_record_count,
        "undated_record_count": len(records) - dated_record_count,
    }

    top_type_items = risk_counts.most_common(5)
    top_type_names = {name for name, _ in top_type_items}
    other_type_count = sum(
        count for name, count in risk_counts.items() if name not in top_type_names
    )
    penalty_type_distribution = [
        {"name": name, "value": count} for name, count in top_type_items
    ]
    if other_type_count:
        penalty_type_distribution.append({"name": "其他类型", "value": other_type_count})

    latest_cases = []
    for case_id, linked_records in case_records.items():
        dates = [record["decision_date"] for record in linked_records]
        organization_names = list(
            dict.fromkeys(
                record["organization"]
                for record in linked_records
                if record["organization"]
            )
        )
        local_risk_counts = Counter(
            record["risk_type"] for record in linked_records if record["risk_type"]
        )
        risk_names = [name for name, _ in local_risk_counts.most_common(2)]
        organization = organization_names[0] if organization_names else "机构未标注"
        if len(organization_names) > 1:
            organization = f"{organization}等{len(organization_names)}家"
        latest_cases.append(
            {
                "external_id": case_id.removesuffix(".txt"),
                "organization": organization,
                "regulator": linked_records[0]["province"] or "地区未标注",
                "violation_type": "、".join(risk_names) or "风险类型未标注",
                "decision_date": max(dates),
                "amount_wan": round(case_amount_yuan[case_id] / 10_000, 2),
            }
        )
    latest_cases.sort(
        key=lambda item: (
            item["decision_date"] != "2025",
            item["decision_date"],
            item["external_id"],
        ),
        reverse=True,
    )

    top_penalties = []
    for case_id, total_yuan in case_amount_yuan.most_common(8):
        linked_records = case_records[case_id]
        top_penalties.append(
            {
                "external_id": case_id.removesuffix(".txt"),
                "organization": next(
                    (
                        record["organization"]
                        for record in linked_records
                        if record["organization"]
                    ),
                    "机构未标注",
                ),
                "regulator": linked_records[0]["province"] or "地区未标注",
                "violation_type": linked_records[0]["risk_type"] or "风险类型未标注",
                "amount_wan": round(total_yuan / 10_000, 2),
            }
        )

    total_amount_yuan = sum(event["amount_yuan"] for event in penalty_events.values())
    amount_case_count = len(case_amount_yuan)
    return {
        "data_year": int(payload.get("data_year") or 2025),
        "data_record_count": len(records),
        "source_files": payload.get("source_files", []),
        "cases": len(case_ids),
        "province_distribution": province_distribution,
        "province_covered": len(province_cases),
        "top_risk_tags": top_risk_tags,
        "risk_tag_count": len(risk_counts),
        "top_organizations": top_organizations[:10],
        "organization_covered": len(organizations),
        "penalty": {
            "total_wan": round(total_amount_yuan / 10_000, 2),
            "case_count": amount_case_count,
            "event_count": len(penalty_events),
            "avg_wan": (
                round(total_amount_yuan / amount_case_count / 10_000, 2)
                if amount_case_count
                else 0
            ),
            "top_cases": top_penalties,
        },
        "penalty_trend": penalty_trend,
        "penalty_type_distribution": penalty_type_distribution,
        "latest_cases": latest_cases[:12],
    }


def dashboard_stats(path: Path = DASHBOARD_DATA_PATH) -> dict:
    """返回由两份 Excel 提取的 2025 年保险监管处罚大图聚合数据。"""
    return aggregate_dashboard_source(load_dashboard_source(path))
