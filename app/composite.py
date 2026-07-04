from __future__ import annotations

import os
from typing import Any

from .config import TOP_K
from .open_source import component_status
from .ragflow_official import retrieve_with_ragflow
from .retrieval import search_cases
from .text import infer_risk_tags, normalize_space
from .workflow import analyze_generalized_risk, build_findings, build_summary, classify_risk_level, suggest_actions


def audit_with_composite_engine(
    text: str,
    top_k: int = TOP_K,
    filters: dict | None = None,
    requested_engine: str = "composite",
) -> dict:
    text = normalize_space(text)
    filters = filters or {}
    status = component_status()
    components = {item["id"]: item for item in status["components"]}
    trace: list[dict[str, Any]] = []

    retrieval = run_ragflow_step(text, top_k, filters, components, trace)
    matches = retrieval["matches"]
    graph_context = run_graphrag_step(matches, components, trace)
    kag_context = run_kag_step(text, matches, graph_context, components, trace)
    result = run_dify_step(text, matches, kag_context, components, trace)

    result.update(
        {
            "engine": "composite" if requested_engine in {"composite", "auto"} else requested_engine,
            "route_trace": trace,
            "component_status": compact_component_status(status),
            "graph_context": graph_context,
            "kag_context": kag_context,
        }
    )
    return result


def run_ragflow_step(text: str, top_k: int, filters: dict, components: dict, trace: list[dict]) -> dict:
    component = components.get("ragflow", {})
    configured_url = os.getenv("RAGFLOW_RETRIEVAL_URL", "")
    api_key = os.getenv("RAGFLOW_API_KEY", "")
    dataset_id = os.getenv("RAGFLOW_DATASET_ID", "")
    if component.get("service_ready") and configured_url and api_key and dataset_id:
        official_result = retrieve_with_ragflow(text, top_k=top_k, filters=filters)
        if official_result:
            trace.append(
                step(
                    "RAGFlow",
                    "official",
                    "已调用 RAGFlow 官方 /api/v1/retrieval 完成知识库检索，并回填本地案例元数据。",
                    "RAGFlow 数据集/API 配置已生效；相似案例召回来自 RAGFlow 服务。",
                )
            )
            return official_result
        trace.append(
            step(
                "RAGFlow",
                "official-fallback",
                "检测到 RAGFlow 服务、检索 API、API Key 和数据集参数，但官方检索未返回可映射案例，已自动回到本地混合索引。",
                "请确认 RAGFlow 数据集已上传 outputs/case_docs 中的 CASE-xxx 文档并完成解析。",
            )
        )
    elif component.get("service_ready"):
        missing = []
        if not configured_url:
            missing.append("RAGFLOW_RETRIEVAL_URL")
        if not api_key:
            missing.append("RAGFLOW_API_KEY")
        if not dataset_id:
            missing.append("RAGFLOW_DATASET_ID")
        trace.append(
            step(
                "RAGFlow",
                "official-service-online",
                "RAGFlow 官方源码容器已运行；当前使用本地混合索引承接赛题案例检索。",
                "还缺少 RAGFlow 数据集/API 配置：" + "、".join(missing) + "。创建数据集并上传导出的案例文档后即可切换官方 retrieval。",
            )
        )
    else:
        trace.append(
            step(
                "RAGFlow",
                "fallback",
                "使用本地混合检索完成 RAGFlow 职责：全文检索 + TF-IDF 语义召回 + 标签增强排序。",
                "RAGFlow 官方服务未启动。",
            )
        )
    return search_cases(text, top_k=top_k, filters=filters)


def run_graphrag_step(matches: list[dict], components: dict, trace: list[dict]) -> dict:
    component = components.get("graphrag", {})
    relations = []
    related_cases = []
    for match in matches:
        for reason in match.get("graph_reasons", []):
            relations.append(
                {
                    "case_title": match["title"],
                    "relation": reason.get("relation"),
                    "target": reason.get("target_id"),
                    "weight": reason.get("weight"),
                }
            )
        for related in match.get("related_case_ids", []):
            related_cases.append({"case_title": match["title"], "related_case_id": related})

    trace.append(
        step(
            "Microsoft GraphRAG",
            "local-graph-index" if component.get("service_ready") else "fallback",
            "完成案例关系扩展：沿违规标签、法规依据、关联案例边补充多跳上下文。",
            "GraphRAG 源码 CLI 已就绪时，可用导出的案例文档跑官方 index/query；完整索引依赖 LLM API Key。当前先使用本地案例图谱执行关系增强。",
        )
    )
    return {
        "relations": relations[:12],
        "related_cases": related_cases[:12],
        "relation_count": len(relations),
    }


def run_kag_step(text: str, matches: list[dict], graph_context: dict, components: dict, trace: list[dict]) -> dict:
    component = components.get("kag", {})
    risk_tags = infer_risk_tags(text)
    law_candidates = []
    for match in matches:
        if match.get("law_basis"):
            law_candidates.append(
                {
                    "case_title": match["title"],
                    "law_basis": match["law_basis"],
                    "risk_tags": match.get("tags", []),
                    "score": match.get("score", 0),
                }
            )

    trace.append(
        step(
            "KAG/OpenSPG",
            "official-service-online" if component.get("service_ready") else "fallback",
            "完成专业知识约束推理：风险标签识别、法规候选聚合、案例证据对齐。",
            "KAG/OpenSPG 产品服务在线时可承接专业图谱构建；当前适配层使用本地标签体系和案例关系图执行轻量 KAG 推理。",
        )
    )
    return {
        "risk_tags": risk_tags,
        "law_candidates": law_candidates[:8],
        "graph_relation_count": graph_context.get("relation_count", 0),
    }


def run_dify_step(text: str, matches: list[dict], kag_context: dict, components: dict, trace: list[dict]) -> dict:
    component = components.get("dify", {})
    risk_tags = kag_context.get("risk_tags", [])
    risk_level = classify_risk_level(text, risk_tags, matches)
    generalization = analyze_generalized_risk(text, risk_tags, matches)
    trace.append(
        step(
            "Dify",
            "official-service-online" if component.get("service_ready") else "fallback",
            "完成审查工作流编排：汇总风险等级、匹配案例、触发词、证据链和下一步建议。",
            "Dify 官方服务在线时可发布 Agent 工作流；当前适配层使用本地工作流生成审查结果。",
        )
    )
    return {
        "input": text,
        "risk_level": risk_level,
        "risk_tags": risk_tags,
        "summary": build_summary(risk_level, risk_tags, matches, generalization),
        "generalization": generalization,
        "findings": build_findings(text, risk_tags, matches, generalization),
        "matched_cases": matches,
        "next_actions": suggest_actions(risk_level, risk_tags, generalization),
    }


def step(component: str, mode: str, action: str, note: str) -> dict:
    return {"component": component, "mode": mode, "action": action, "note": note}


def compact_component_status(status: dict) -> list[dict]:
    return [
        {
            "id": item["id"],
            "name": item["name"],
            "source_ready": item["source_ready"],
            "service_ready": item["service_ready"],
            "service_detail": item.get("service_detail", ""),
            "head": item.get("head", ""),
        }
        for item in status["components"]
    ]
