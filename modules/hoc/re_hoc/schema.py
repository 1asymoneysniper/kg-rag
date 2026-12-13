ENTITY_TYPES = ["ACT", "CAU", "EQU", "EQUN", "MAT", "RES", "SAT"]
RELATION_TYPES = ["无关系", "导致", "保护", "达到", "对应", "输入"]

ENTITY_TO_ID = {label: index for index, label in enumerate(ENTITY_TYPES)}
RELATION_TO_ID = {label: index for index, label in enumerate(RELATION_TYPES)}
ID_TO_RELATION = {index: label for label, index in RELATION_TO_ID.items()}

# Directional HAZOP schema. The no-relation class remains available for every
# pair. These rules are applied to candidate generation and final decoding.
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


def allowed_labels(head_type, tail_type):
    labels = ["无关系"]
    labels.extend(
        relation
        for relation, pairs in ALLOWED_RELATIONS.items()
        if (head_type, tail_type) in pairs
    )
    return labels
