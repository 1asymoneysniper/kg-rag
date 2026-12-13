ENTITY_TYPES = ("ACT", "CAU", "EQU", "EQUN", "MAT", "RES", "SAT")
RELATION_TYPES = ("导致", "保护", "达到", "对应", "输入")
SBCHA_LABEL_TO_ID = {
    "O": 0,
    "ACT": 1,
    "CAU": 2,
    "EQU": 3,
    "EQUN": 4,
    "MAT": 5,
    "RES": 6,
    "SAT": 7,
}
HOC_RELATION_TO_ID = {"无关系": 0, **{label: i + 1 for i, label in enumerate(RELATION_TYPES)}}

ALLOWED_RELATIONS = {
    "导致": {
        ("CAU", "SAT"), ("CAU", "RES"),
        ("SAT", "SAT"), ("SAT", "RES"),
        ("RES", "SAT"), ("RES", "RES"),
    },
    "保护": {("ACT", "SAT"), ("ACT", "RES")},
    "达到": {
        ("MAT", "SAT"), ("MAT", "RES"),
        ("EQUN", "SAT"), ("EQUN", "RES"),
        ("EQU", "SAT"), ("EQU", "RES"),
    },
    "对应": {("EQU", "EQUN")},
    "输入": {("MAT", "EQU"), ("MAT", "EQUN")},
}


def relation_is_allowed(relation, head_type, tail_type):
    return (head_type, tail_type) in ALLOWED_RELATIONS.get(relation, set())
