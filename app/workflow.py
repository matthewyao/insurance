from __future__ import annotations

from .config import TOP_K
from .retrieval import search_cases
from .text import RISK_LEXICON, infer_risk_tags, normalize_space


HIGH_COVERAGE_SCORE = 0.22
MEDIUM_COVERAGE_SCORE = 0.10
RELATED_CASE_SCORE = 0.10

RISK_ONTOLOGY = {
    "销售误导": {
        "basis": "销售宣传、产品说明或客户告知可能存在误导性表述。",
        "law_basis": ["保险销售行为可回溯管理要求", "保险消费者权益保护相关规定"],
        "evidence": ["销售话术与宣传材料", "投保提示书", "双录记录", "客户风险提示确认记录"],
    },
    "内控缺陷": {
        "basis": "业务审批、复核、权限或制度执行可能存在控制缺口。",
        "law_basis": ["保险公司内部控制基本准则", "保险机构合规管理相关规定"],
        "evidence": ["审批流日志", "岗位权限配置", "内控制度文本", "抽样复核记录"],
    },
    "虚假材料": {
        "basis": "业务材料、凭证或系统记录可能存在不真实、不完整或被人为篡改情形。",
        "law_basis": ["保险法关于真实记录和如实报送的要求"],
        "evidence": ["原始凭证", "影像件与签章记录", "系统修改日志", "经办人与复核人说明"],
    },
    "费用套取": {
        "basis": "手续费、佣金或费用列支可能与真实业务不一致。",
        "law_basis": ["保险公司财务业务数据真实性相关监管要求"],
        "evidence": ["费用申请单", "付款流水", "服务合同", "业务真实性证明"],
    },
    "理赔违规": {
        "basis": "理赔受理、核赔、赔付时效或拒赔理由可能损害客户权益。",
        "law_basis": ["保险法关于理赔义务和及时赔付的要求"],
        "evidence": ["报案记录", "核赔意见", "拒赔通知", "赔付时效记录"],
    },
    "信息披露": {
        "basis": "免责条款、退保损失、费用扣除或产品关键信息可能未充分提示。",
        "law_basis": ["保险条款提示说明义务", "保险消费者知情权保护要求"],
        "evidence": ["产品说明书", "投保页面留痕", "提示说明录音录像", "客户确认记录"],
    },
    "客户信息": {
        "basis": "客户数据采集、使用、共享或留存可能超出授权范围。",
        "law_basis": ["个人信息保护相关要求", "保险机构客户信息保护监管要求"],
        "evidence": ["客户授权书", "数据访问日志", "第三方调用记录", "脱敏与留存策略"],
    },
    "反洗钱": {
        "basis": "客户身份识别、可疑交易监测或尽职调查可能不到位。",
        "law_basis": ["反洗钱法", "金融机构客户尽职调查和客户身份资料保存要求"],
        "evidence": ["客户身份识别材料", "可疑交易监测记录", "受益所有人识别记录", "人工复核意见"],
    },
    "数据报送": {
        "basis": "监管报表、统计口径或取数链路可能存在不一致或质量缺陷。",
        "law_basis": ["监管统计报送和数据质量管理要求"],
        "evidence": ["报送口径说明", "取数脚本", "源表数据", "补录与更正记录"],
    },
    "准备金管理": {
        "basis": "准备金计提、精算假设或未决赔案估计可能影响偿付能力与财务真实性。",
        "law_basis": ["保险公司准备金管理和精算监管要求"],
        "evidence": ["精算假设", "准备金计算底稿", "未决赔案清单", "模型校验记录"],
    },
    "互联网营销": {
        "basis": "线上销售页面、默认选项或促销表述可能影响客户真实意思表示。",
        "law_basis": ["互联网保险业务监管办法", "保险销售可回溯要求"],
        "evidence": ["页面截图与版本记录", "埋点日志", "投保流程留痕", "活动规则"],
    },
    "回访双录": {
        "basis": "回访或录音录像记录可能不完整，无法支撑销售过程可回溯。",
        "law_basis": ["保险销售行为可回溯管理要求"],
        "evidence": ["双录视频", "回访问卷", "质检记录", "客户确认记录"],
    },
    "偿付能力": {
        "basis": "资本、资产穿透或风险最低资本计量可能影响偿付能力披露准确性。",
        "law_basis": ["保险公司偿付能力监管规则"],
        "evidence": ["偿付能力报告", "资产穿透底稿", "风险资本计算表", "董事会审议材料"],
    },
    "公司治理": {
        "basis": "关联交易、董事会决策或利益冲突管理可能未履行治理程序。",
        "law_basis": ["保险公司治理监管要求", "关联交易管理办法"],
        "evidence": ["董事会决议", "关联方清单", "定价依据", "利益冲突回避记录"],
    },
    "算法治理": {
        "basis": "自动核保、自动定价或自动决策模型可能存在黑箱、偏差或解释不足。",
        "law_basis": ["金融机构算法模型治理要求", "消费者公平对待和知情权保护要求"],
        "evidence": ["模型说明文档", "特征清单与训练数据说明", "拒保/调价原因记录", "人工申诉复核记录"],
    },
    "消费者权益": {
        "basis": "客户知情权、解释权、申诉权或公平交易权可能受到影响。",
        "law_basis": ["金融消费者权益保护相关规定", "保险消费者权益保护监管要求"],
        "evidence": ["客户告知材料", "投诉与申诉记录", "处理时效记录", "补偿或纠偏方案"],
    },
    "适当性管理": {
        "basis": "产品风险等级、客户画像或风险承受能力可能没有充分匹配。",
        "law_basis": ["金融产品适当性管理要求", "保险销售行为管理要求"],
        "evidence": ["客户风险测评", "产品风险评级", "匹配规则", "销售人员说明记录"],
    },
    "外包管理": {
        "basis": "第三方服务商、外包接口或委外流程可能带来数据、安全与责任边界风险。",
        "law_basis": ["金融机构外包风险管理要求", "保险机构信息科技风险管理要求"],
        "evidence": ["外包合同", "服务商准入评估", "数据接口日志", "安全审计与应急预案"],
    },
}


def audit_text(text: str, top_k: int = TOP_K, filters: dict | None = None) -> dict:
    text = normalize_space(text)
    risk_tags = infer_risk_tags(text)
    retrieval = search_cases(text, top_k=top_k, filters=filters)
    matches = retrieval["matches"]
    risk_level = classify_risk_level(text, risk_tags, matches)
    generalization = analyze_generalized_risk(text, risk_tags, matches)
    findings = build_findings(text, risk_tags, matches, generalization)
    return {
        "input": text,
        "risk_level": risk_level,
        "risk_tags": risk_tags,
        "summary": build_summary(risk_level, risk_tags, matches, generalization),
        "generalization": generalization,
        "findings": findings,
        "matched_cases": matches,
        "next_actions": suggest_actions(risk_level, risk_tags, generalization),
    }


def classify_risk_level(text: str, risk_tags: list[str], matches: list[dict]) -> str:
    if not risk_tags and not matches:
        return "低"
    top_score = max((match["score"] for match in matches), default=0.0)
    score = len(risk_tags) * 1.5
    if matches:
        score += top_score * 4
    high_signal = ["伪造", "套取", "虚假", "承诺收益", "泄露", "反洗钱"]
    if any(word in text for word in high_signal):
        score += 2
    if score >= 6:
        return "高"
    if risk_tags and top_score >= 0.2:
        return "中"
    if risk_tags and top_score < MEDIUM_COVERAGE_SCORE and (len(risk_tags) >= 2 or any(tag in risk_tags for tag in ["算法治理", "消费者权益", "反洗钱", "客户信息"])):
        return "中"
    if score >= 3:
        return "中"
    return "低"


def analyze_generalized_risk(text: str, risk_tags: list[str], matches: list[dict]) -> dict:
    top_score = max((match["score"] for match in matches), default=0.0)
    if top_score >= HIGH_COVERAGE_SCORE:
        coverage_level = "高"
    elif top_score >= MEDIUM_COVERAGE_SCORE:
        coverage_level = "中"
    else:
        coverage_level = "低"

    is_out_of_kb = coverage_level == "低"
    hypotheses = []
    for tag in risk_tags:
        ontology = RISK_ONTOLOGY.get(tag, {})
        trigger_words = [kw for kw in RISK_LEXICON.get(tag, []) if kw in text]
        related_cases = [
            {"title": match["title"], "score": match["score"], "law_basis": match["law_basis"]}
            for match in matches
            if match.get("score", 0) >= RELATED_CASE_SCORE
            and (tag in match.get("tags", []) or tag in (match.get("violation_type") or ""))
        ][:3]
        confidence = 0.42 + min(0.24, len(trigger_words) * 0.06) + min(0.24, top_score)
        if related_cases:
            confidence += 0.08
        hypotheses.append(
            {
                "risk_type": tag,
                "confidence": round(min(0.95, confidence), 2),
                "trigger_words": trigger_words,
                "basis": ontology.get("basis", f"输入材料命中{tag}相关监管语义。"),
                "possible_law_basis": ontology.get("law_basis", ["需结合具体业务和监管条款人工确认"]),
                "evidence_to_check": ontology.get("evidence", ["业务原始材料", "系统操作日志", "审批和复核记录"]),
                "related_cases": related_cases,
                "source": "风险本体泛化" if is_out_of_kb else "案例库证据 + 风险本体",
            }
        )

    if is_out_of_kb and risk_tags:
        coverage_note = "知识库未找到高相似处罚案例，以下判断来自风险词表、监管本体和证据清单推理，适合作为人工复核线索。"
    elif is_out_of_kb:
        coverage_note = "知识库和风险本体均未发现明显命中，建议作为低风险或未知新类型进入人工抽检。"
    else:
        coverage_note = "知识库存在可参考案例，审查结论以案例证据为主，并结合风险本体补充核查项。"

    return {
        "coverage_level": coverage_level,
        "top_match_score": round(top_score, 4),
        "is_out_of_kb": is_out_of_kb,
        "coverage_note": coverage_note,
        "risk_hypotheses": hypotheses,
        "kb_recommendation": "如人工确认该材料构成新型违规，建议沉淀为新案例并补充法规条款、标签和关系边。"
        if is_out_of_kb and risk_tags
        else "",
    }


def build_summary(risk_level: str, risk_tags: list[str], matches: list[dict], generalization: dict | None = None) -> str:
    generalization = generalization or analyze_generalized_risk("", risk_tags, matches)
    coverage_level = generalization.get("coverage_level", "低")
    top_score = generalization.get("top_match_score", 0)
    if generalization.get("is_out_of_kb") and risk_tags:
        tag_text = "、".join(risk_tags)
        return (
            f"当前材料初步风险等级为{risk_level}，知识库覆盖度为{coverage_level}（最高相似分 {top_score}）。"
            f"未检索到高相似处罚案例，但基于风险本体识别出{tag_text}风险，建议按泛化核查项进入人工复核。"
        )
    if generalization.get("is_out_of_kb"):
        return (
            f"当前材料初步风险等级为{risk_level}，知识库覆盖度为{coverage_level}（最高相似分 {top_score}）。"
            "暂未命中明确风险类型，建议保留为未知类型样本并进行抽检确认。"
        )
    if not matches:
        return f"当前材料初步风险等级为{risk_level}，知识库中未检索到高度相似处罚案例。"
    top = matches[0]
    tag_text = "、".join(risk_tags) if risk_tags else "待进一步确认"
    return (
        f"当前材料初步风险等级为{risk_level}，知识库覆盖度为{coverage_level}，疑似风险类型为{tag_text}。"
        f"最相似案例为《{top['title']}》，匹配分 {top['score']}，"
        f"建议结合其处罚依据和事实描述进行复核。"
    )


def build_findings(text: str, risk_tags: list[str], matches: list[dict], generalization: dict | None = None) -> list[dict]:
    generalization = generalization or analyze_generalized_risk(text, risk_tags, matches)
    is_out_of_kb = generalization.get("is_out_of_kb", False)
    findings = []
    for tag in risk_tags:
        keywords = [kw for kw in RISK_LEXICON.get(tag, []) if kw in text]
        related_cases = [
            {"title": match["title"], "score": match["score"], "law_basis": match["law_basis"]}
            for match in matches
            if match.get("score", 0) >= RELATED_CASE_SCORE
            and (tag in match.get("tags", []) or tag in (match.get("violation_type") or ""))
        ][:3]
        if is_out_of_kb:
            reason = f"输入材料出现{tag}相关表述，但知识库未找到高相似案例；当前结论来自风险本体泛化和证据清单推理。"
        elif related_cases:
            reason = f"输入材料出现{tag}相关表述，且知识库中存在可参考的相近处罚事实。"
        else:
            reason = f"输入材料出现{tag}相关表述，案例库证据较弱，建议结合泛化核查项人工确认。"
        findings.append(
            {
                "risk_type": tag,
                "trigger_words": keywords,
                "reason": reason,
                "related_cases": related_cases,
            }
        )
    reliable_matches = [match for match in matches if match.get("score", 0) >= RELATED_CASE_SCORE]
    if not findings and reliable_matches:
        findings.append(
            {
                "risk_type": "相似案例提示",
                "trigger_words": [],
                "reason": "未命中内置风险词，但语义检索发现相似监管处罚案例。",
                "related_cases": [
                    {"title": match["title"], "score": match["score"], "law_basis": match["law_basis"]}
                    for match in reliable_matches[:3]
                ],
            }
        )
    return findings


def suggest_actions(risk_level: str, risk_tags: list[str], generalization: dict | None = None) -> list[str]:
    actions = [
        "核对业务材料与处罚案例中的违法事实是否存在一致情形。",
        "保留匹配案例原文片段、处罚依据和内部审查意见，形成可追溯证据链。",
    ]
    if generalization and generalization.get("is_out_of_kb") and risk_tags:
        actions[0] = "当前属于知识库外泛化判断，先按风险本体核查事实、证据和适用监管条款。"
    if "销售误导" in risk_tags:
        actions.append("复核宣传材料、销售话术、客户风险提示和双录记录。")
    if "虚假材料" in risk_tags or "费用套取" in risk_tags:
        actions.append("抽查原始凭证、费用流向、签章真实性和审批链路。")
    if "客户信息" in risk_tags:
        actions.append("检查客户授权、数据使用范围、访问日志和脱敏策略。")
    for hypothesis in (generalization or {}).get("risk_hypotheses", [])[:3]:
        evidence = "、".join(hypothesis.get("evidence_to_check", [])[:3])
        if evidence:
            actions.append(f"针对{hypothesis['risk_type']}补充核查：{evidence}。")
    if risk_level == "高":
        actions.insert(0, "建议升级至合规负责人复核，并暂停相关高风险操作。")
    return list(dict.fromkeys(actions))
