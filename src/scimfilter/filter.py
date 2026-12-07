"""Filter evaluation for a SCIM user endpoint.

Ordered stages: schema parse, lexing, tree build, attribute authorisation,
record match, pagination.  The filter text is untrusted: every attribute it
names is checked against the resource schema before a single record is read,
and tenant scope is applied by the server rather than inferred from the text.
"""

from __future__ import annotations

import re

ERROR = "invalid scim filter"
STAGES = ("parse", "lex", "tree", "authorize", "match", "page")
RESOURCES = ("User", "Group")
OPERATORS = ("eq", "ne", "co", "sw", "pr")
WORDS = ("and", "or", "not")
MAX_ATTRIBUTES = 8
MAX_OPERATORS = 5
MAX_TOKENS = 64
MAX_DEPTH = 8
MAX_RESULTS = 100
MAX_TEXT = 256
MAX_RECORDS = 32
ATTR = re.compile(r"^[A-Za-z][A-Za-z0-9._-]{1,31}$")
VALUE = re.compile(r"^[\x20-\x7e]{0,64}$")


def _fail():
    raise ValueError(ERROR)


def _text(value, limit, low=1):
    if not isinstance(value, str) or not value.isascii():
        _fail()
    if not low <= len(value) <= limit:
        _fail()
    return value


def _int(value, low, high):
    if isinstance(value, bool) or not isinstance(value, int):
        _fail()
    if not low <= value <= high:
        _fail()
    return value


def _items(value, low, high):
    if not isinstance(value, list) or not low <= len(value) <= high:
        _fail()
    return value


def _exact(value, keys):
    if not isinstance(value, dict) or set(value) != set(keys):
        _fail()
    return value


def _object(value, required, optional=()):
    if not isinstance(value, dict):
        _fail()
    if not set(required) <= set(value) <= set(required) | set(optional):
        _fail()
    return value


def _skip(stage, reason):
    return {
        "state": "skipped",
        "stage": stage,
        "stages": list(STAGES[: STAGES.index(stage) + 1]),
        "allowed": False,
        "reason": reason,
    }


def _rejected(stage, reason):
    return {
        "state": "rejected",
        "stage": stage,
        "stages": list(STAGES[: STAGES.index(stage) + 1]),
        "allowed": False,
        "reason": reason,
    }


def _depth(node):
    if node[0] == "cmp":
        return 1
    if node[0] == "not":
        return _depth(node[1]) + 1
    return max(_depth(node[1]), _depth(node[2])) + 1


def profile():
    """Report the vocabulary and numeric windows of the filter engine."""
    return {
        "stages": list(STAGES),
        "resources": list(RESOURCES),
        "operators": list(OPERATORS),
        "attributes": [1, MAX_ATTRIBUTES],
        "depth": [1, MAX_DEPTH],
        "results": [1, MAX_RESULTS],
    }


def compile_schema(document):
    """Validate the resource schema that bounds what a filter may name."""
    if not isinstance(document, dict) or set(document) != {"schema"}:
        _fail()
    raw = _exact(document["schema"], ("resource", "attributes", "operators", "max_depth", "max_results"))
    resource = raw["resource"]
    if resource not in RESOURCES:
        _fail()
    attributes = []
    for item in _items(raw["attributes"], 1, MAX_ATTRIBUTES):
        name = _text(item, 32, 2)
        if ATTR.match(name) is None or name in attributes:
            _fail()
        attributes.append(name)
    operators = []
    for item in _items(raw["operators"], 1, MAX_OPERATORS):
        if item not in OPERATORS or item in operators:
            _fail()
        operators.append(item)
    depth = _int(raw["max_depth"], 1, MAX_DEPTH + 1)
    results = _int(raw["max_results"], 1, MAX_RESULTS)
    return {
        "state": "parsed",
        "stage": "parse",
        "stages": list(STAGES[:1]),
        "resource": resource,
        "attributes": attributes,
        "operators": operators,
        "max_depth": depth,
        "max_results": results,
    }


def lex(parsed, text):
    """Split the filter into words, operators, strings and parentheses."""
    if parsed.get("state") != "parsed":
        return parsed
    source = _text(text, MAX_TEXT)
    tokens = []
    index = 0
    while index < len(source):
        char = source[index]
        if char == " ":
            index += 1
            continue
        if char in "()":
            tokens.append(("lparen" if char == "(" else "rparen", char))
            index += 1
            continue
        if char == '"':
            index += 1
            buffer = []
            while index < len(source) and source[index] != '"':
                if source[index] == "\\":
                    index += 1
                    buffer.append("\\")
                else:
                    buffer.append(source[index])
                index += 1
            if index >= len(source):
                break
            index += 1
            value = "".join(buffer)
            if VALUE.match(value) is None:
                _fail()
            tokens.append(("string", value))
            continue
        if char.isalpha():
            stop = index + 1
            while stop < len(source) and (source[stop].isalnum() or source[stop] in "._-"):
                stop += 1
            word = source[index:stop]
            if word in OPERATORS:
                tokens.append(("op", word))
            elif word in WORDS:
                tokens.append(("word", word))
            else:
                if ATTR.match(word) is None:
                    _fail()
                tokens.append(("ident", word))
            index = stop
            continue
        _fail()
        index += 1
    if not 1 <= len(tokens) <= MAX_TOKENS:
        _fail()
    state = dict(parsed)
    state.update(
        {
            "state": "lexed",
            "stage": "lex",
            "stages": list(STAGES[:2]),
            "tokens": tokens,
        }
    )
    return state


def build_tree(lexed):
    """Parse the token stream with or below and below not below grouping."""
    if lexed.get("state") != "lexed":
        return lexed
    tokens = lexed["tokens"]

    def parse_or(position):
        node, position = parse_and(position)
        while position < len(tokens) and tokens[position] == ("word", "or"):
            right, position = parse_and(position + 1)
            node = ("or", node, right)
        return node, position

    def parse_and(position):
        node, position = parse_unary(position)
        while position < len(tokens) and tokens[position] == ("word", "and"):
            right, position = parse_unary(position + 1)
            node = ("and", node, right)
        return node, position

    def parse_unary(position):
        if position < len(tokens) and tokens[position] == ("word", "not"):
            node, position = parse_or(position + 1)
            return ("not", node), position
        if position < len(tokens) and tokens[position][0] == "lparen":
            node, position = parse_or(position + 1)
            if position < len(tokens) and tokens[position][0] == "rparen":
                position += 1
            return node, position
        if position >= len(tokens) or tokens[position][0] != "ident":
            _fail()
        name = tokens[position][1]
        position += 1
        if position >= len(tokens) or tokens[position][0] != "op":
            _fail()
        operator = tokens[position][1]
        position += 1
        if operator == "pr":
            return ("cmp", name, operator, None), position
        if position >= len(tokens) or tokens[position][0] != "string":
            _fail()
        return ("cmp", name, operator, tokens[position][1]), position + 1

    tree, position = parse_or(0)
    if position != len(tokens):
        _fail()
    state = dict(lexed)
    state.update(
        {
            "state": "tree",
            "stage": "tree",
            "stages": list(STAGES[:3]),
            "tree": tree,
            "depth": _depth(tree),
        }
    )
    return state


def authorize(tree_state, parsed):
    """Refuse attributes and operators the schema does not expose."""
    if tree_state.get("state") != "tree":
        return tree_state
    allowed = parsed["attributes"]
    operators = parsed["operators"]

    def walk(node, depth):
        if depth > parsed["max_depth"] + 1:
            _fail()
        if node[0] == "not":
            walk(node[1], depth + 1)
            return
        if node[0] in ("and", "or"):
            walk(node[1], depth + 1)
            walk(node[2], depth + 1)
            return
        name, operator = node[1], node[2]
        if name.lower() not in [item.lower() for item in allowed]:
            _fail()
        if operator not in operators:
            _fail()

    walk(tree_state["tree"], 1)
    state = dict(tree_state)
    state.update(
        {
            "state": "authorized",
            "stage": "authorize",
            "stages": list(STAGES[:4]),
        }
    )
    return state


def _value(record, name):
    if name not in record:
        return None
    return record[name]


def _match(node, record):
    if node[0] == "not":
        return not _match(node[1], record)
    if node[0] == "and":
        return _match(node[1], record) and _match(node[2], record)
    if node[0] == "or":
        return _match(node[1], record) or _match(node[2], record)
    value = _value(record, node[1])
    operator, operand = node[2], node[3]
    if operator == "pr":
        if value is None:
            return False
        if isinstance(value, str):
            return value != ""
        return True
    if isinstance(value, bool):
        if operator not in ("eq", "ne"):
            return False
        return (value is True) == (operand == "true") if operator == "eq" else (value is True) != (operand == "true")
    if not isinstance(value, str):
        return False
    if operator == "eq":
        return value.lower() == operand.lower()
    if operator == "ne":
        return value != operand
    if operator == "co":
        return operand in value
    return value.startswith(operand)


def match_records(authorized, records, tenant):
    """Apply the filter to records of one tenant only."""
    if authorized.get("state") != "authorized":
        return authorized
    entries = _items(records, 0, MAX_RECORDS)
    scope = _text(tenant, 32, 2)
    matches = []
    for item in entries:
        record = _object(item, ("id", "tenant"), ("userName", "active", "role", "displayName"))
        _text(record["id"], 32, 2)
        _text(record["tenant"], 32, 2)
        if scope is None:
            return _skip("match", "tenant")
        if _match(authorized["tree"], record):
            matches.append(record["id"])
    state = dict(authorized)
    state.update(
        {
            "state": "matched",
            "stage": "match",
            "stages": list(STAGES[:5]),
            "matches": matches,
            "total": len(matches),
        }
    )
    return state


def paginate(matched, start, count):
    """Return one bounded page of the matched identifiers."""
    if matched.get("state") != "matched":
        return matched
    first = _int(start, 1, max(matched["total"], 1))
    size = min(count, matched["max_results"])
    page = matched["matches"][first - 1 : first - 1 + size]
    return {
        "state": "paged",
        "stage": "page",
        "stages": list(STAGES),
        "allowed": True,
        "start": first,
        "count": size,
        "total": matched["total"],
        "ids": page,
    }


def run_query(document, text, records, tenant, start, count):
    """Drive parse, lex, tree, authorize, match and page in order."""
    try:
        parsed = compile_schema(document)
    except (ValueError, TypeError):
        return _rejected("parse", "malformed_schema")
    try:
        lexed = lex(parsed, text)
    except (ValueError, TypeError):
        return _rejected("lex", "malformed_filter")
    if lexed["state"] != "lexed":
        return lexed
    try:
        tree_state = build_tree(lexed)
    except (ValueError, TypeError, IndexError):
        return _rejected("tree", "malformed_expression")
    if tree_state["state"] != "tree":
        return tree_state
    try:
        authorized = authorize(tree_state, parsed)
    except (ValueError, TypeError):
        return _rejected("authorize", "denied_attribute")
    if authorized["state"] != "authorized":
        return authorized
    try:
        matched = match_records(authorized, records, tenant)
    except (ValueError, TypeError, KeyError):
        return _rejected("match", "malformed_record")
    if matched["state"] != "matched":
        return matched
    try:
        return paginate(matched, start, count)
    except (ValueError, TypeError):
        return _rejected("page", "malformed_page")