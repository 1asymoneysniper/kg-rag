import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from modules.rag.online import model_for_online

TASKS = {"cause": ("导致", "incoming"), "effect": ("导致", "outgoing"), "safeguard": ("保护", "incoming")}
CONDITIONS = ("正常运行", "异常工况", "开工", "停工", "开车", "停车", "检修", "切换")
EQUIPMENT = re.compile(
    r"[A-Za-z]{1,6}-?\d+[A-Za-z]?|[\u4e00-\u9fff]{0,12}?(?:分离器|反应器|换热器|压缩机|储罐|加热炉|泵|塔)"
)
STATE = re.compile(r"(液位|温度|压力|流量|压差|浓度)(偏高|偏低|过高|过低|升高|降低|异常|高|低)")


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent: Literal["knowledge_qa", "search", "extract", "trace", "clarify"]
    entity: str | None = Field(None, max_length=100)
    entity_type: Literal["EQU", "EQUN", "MAT", "ACT", "CAU", "SAT", "RES"] | None = None
    state: str | None = Field(None, max_length=80)
    target: Literal["cause", "effect", "safeguard", "general"] = "general"
    unit: str | None = Field(None, max_length=100)
    condition: str | None = Field(None, max_length=60)
    ordinal: int = Field(1, ge=1, le=100)
    turn: int | None = Field(None, ge=1, le=10000)
    use_history: bool = False
    need_clarification: bool = False
    relation: Literal["导致", "保护", "对应", "输入", "达到"] | None = None
    direction: Literal["incoming", "outgoing"] | None = None


def number(value):
    if value.isdigit():
        return int(value)
    digits = "零一二三四五六七八九"
    if "十" in value:
        tens, _, units = value.partition("十")
        return (digits.index(tens) if tens else 1) * 10 + (digits.index(units) if units else 0)
    return digits.index(value)


def classify(text, previous):
    unit_match = re.search(r"([一-龥A-Za-z0-9-]{2,20}装置)", text)
    unit = unit_match[1] if unit_match else None
    entity = EQUIPMENT.search(text.replace(unit, "") if unit else text)
    name = re.sub(r"^(请问|请查找|查询|那|关于|请说明|请介绍|请查询)", "", entity[0]) if entity else None
    state = STATE.search(text)
    if name:
        for prefix in (*CONDITIONS, "时", "的", "在"):
            name = name.removeprefix(prefix)
        name = name.removeprefix("时").removeprefix("的")
    condition = next((c for c in CONDITIONS if c in text), None)
    ordinal = re.search(r"第([一二三四五六七八九十]|\d{1,2})条", text)
    turn = re.search(r"第([一二三四五六七八九十]|\d{1,3})轮", text)
    target = next(
        (
            key
            for key, pattern in [
                ("safeguard", "措施|保护|防护"),
                ("effect", "后果|影响|导致什么"),
                ("cause", "原因|成因|为什么"),
            ]
            if re.search(pattern, text)
        ),
        "general",
    )
    follow = bool(
        re.search(r"^(那|它|该|这个|还有|上述|其)|对应的原文|呢[？?]?$", text)
        or not name
        and not state
        and target != "general"
    )
    if re.search("提取|抽取|识别.*实体", text):
        return Plan(intent="extract"), "规则"
    if any(m and m[1].isdigit() and int(m[1]) == 0 for m in (ordinal, turn)):
        return Plan(intent="clarify", need_clarification=True), "规则"
    if (ordinal or turn or "上一轮" in text) and re.search("来源|哪里|原文|依据|出处|证据", text):
        return Plan(
            intent="trace",
            ordinal=number(ordinal[1]) if ordinal else 1,
            turn=number(turn[1]) if turn else None,
            use_history=True,
        ), "规则"
    if re.search("原文|原句|检索|查找.*报告", text):
        intent = "search"
    elif name or state or follow or target != "general":
        intent = "knowledge_qa"
    else:
        try:
            model = model_for_online()
            if model:
                result = model.with_structured_output(Plan, method="function_calling").invoke(
                    [
                        (
                            "system",
                            "识别知识问答、原文检索、仅抽取输入文字、历史引用追溯或澄清。不要补造实体。",
                        ),
                        ("human", text),
                    ]
                )
                plan = Plan.model_validate(result)
                if plan.need_clarification:
                    plan.intent = "clarify"
                if plan.target in TASKS:
                    plan.relation, plan.direction = TASKS[plan.target]
                return plan, "LLM"
        except Exception:
            pass
        intent = "knowledge_qa" if len(text) >= 4 else "clarify"
    if follow and not previous and not name and not state and (intent != "search" or "对应" in text):
        return Plan(intent="clarify", need_clarification=True), "规则"
    if previous and follow:
        unit = unit or previous.get("unit")
        name = name or previous.get("entity")
        condition = condition or previous.get("condition")
        if target == "general":
            target = previous.get("target", target)
    relation, direction = TASKS.get(target, (None, None))
    return Plan(
        intent=intent,
        unit=unit,
        entity=name,
        entity_type=("EQUN" if re.search(r"\d", name) else "EQU") if name else None,
        state=state[0] if state else previous.get("state") if follow else None,
        target=target,
        condition=condition,
        use_history=bool(previous and follow),
        relation=relation,
        direction=direction,
    ), "规则"
