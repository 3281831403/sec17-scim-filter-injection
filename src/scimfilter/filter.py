"""Filter evaluation for a SCIM user endpoint.

Ordered stages: schema parse, lexing, tree build, attribute authorisation,
record match, pagination.  The filter text is untrusted and every stage is
bounded:

* the resource schema pins the attribute/operator vocabulary and the closed
  windows for depth and result count;
* the lexer rejects text outside the accepted character set, over-length text
  and over-large token streams, decodes only ``\\"`` and ``\\\\`` escapes and
  requires every string to be closed;
* the parser builds a tree with or below and below and below not precedence,
  requires paired parentheses and leaves no residual tokens;
* authorisation matches attribute names character-for-character against the
  schema whitelist (case differences never match), checks operators and the
  tree depth before any record is read;
* matching is case-sensitive and the server enforces the tenant context: a
  batch containing a record whose tenant differs from the context is refused
  wholesale;
* pagination parameters must lie inside their closed intervals; out-of-range
  requests are rejected, never truncated.

Every rejection keeps the stage prefix already traversed together with a
reason.  The pipeline is deterministic and never mutates its inputs.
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
PRINTABLE = set(chr(code) for code in range(0x20, 0x7F))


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
    """Validate the resource schema that bounds what a filter may name.

    Attribute and operator lists are deduplicated and every entry must take a
    whitelist/grammar value; ``max_depth`` and ``max_results`` must sit inside
    their closed windows.
    """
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
    depth = _int(raw["max_depth"], 1, MAX_DEPTH)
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


def _scan_string(source, index):
    """Scan a quoted string starting just after its opening quote.

    Returns ``(decoded_value, next_index)``.  Only ``\\"`` and ``\\\\`` are
    valid escapes; any other backslash sequence, non-printable character or
    missing closing quote rejects the whole text.
    """
    buffer = []
    length = len(source)
    closed = False
    while index < length:
        char = source[index]
        if char == '"':
            closed = True
            index += 1
            break
        if char == "\\":
            if index + 1 >= length:
                _fail()
            escaped = source[index + 1]
            if escaped == '"':
                buffer.append('"')
            elif escaped == "\\":
                buffer.append("\\")
            else:
                _fail()
            index += 2
            continue
        if char not in PRINTABLE:
            _fail()
        buffer.append(char)
        index += 1
    if not closed:
        _fail()
    value = "".join(buffer)
    if VALUE.match(value) is None:
        _fail()
    return value, index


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
            value, index = _scan_string(source, index + 1)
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
        # Any character outside the accepted filter character set is rejected.
        _fail()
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
    """Parse the token stream.

    Precedence, lowest to highest: ``or`` < ``and`` < ``not`` < primary
    (comparison or parenthesised group).  Parentheses must be paired and the
    token stream must be fully consumed.
    """
    if lexed.get("state") != "lexed":
        return lexed
    tokens = lexed["tokens"]
    position = 0

    def parse_or():
        nonlocal position
        node = parse_and()
        while position < len(tokens) and tokens[position] == ("word", "or"):
            position += 1
            right = parse_and()
            node = ("or", node, right)
        return node

    def parse_and():
        nonlocal position
        node = parse_unary()
        while position < len(tokens) and tokens[position] == ("word", "and"):
            position += 1
            right = parse_unary()
            node = ("and", node, right)
        return node

    def parse_unary():
        nonlocal position
        if position < len(tokens) and tokens[position] == ("word", "not"):
            position += 1
            # NOT binds only to the immediately following unary/primary, so
            # its precedence is above the whole AND/OR chains.
            return ("not", parse_unary())
        return parse_primary()

    def parse_primary():
        nonlocal position
        if position >= len(tokens):
            _fail()
        token = tokens[position]
        if token[0] == "lparen":
            position += 1
            node = parse_or()
            if position >= len(tokens) or tokens[position][0] != "rparen":
                _fail()
            position += 1
            return node
        if token[0] != "ident":
            _fail()
        name = token[1]
        position += 1
        if position >= len(tokens) or tokens[position][0] != "op":
            _fail()
        operator = tokens[position][1]
        position += 1
        if operator == "pr":
            return ("cmp", name, operator, None)
        if position >= len(tokens) or tokens[position][0] != "string":
            _fail()
        operand = tokens[position][1]
        position += 1
        return ("cmp", name, operator, operand)

    tree = parse_or()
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
    """Refuse attributes, operators and depths outside the schema.

    This runs before any record is read.  Attribute names must match a schema
    entry character-for-character (case differences are not matches), the
    operator must be in the schema's operator list and the tree depth must not
    exceed the schema's ``max_depth``.
    """
    if tree_state.get("state") != "tree":
        return tree_state
    allowed = parsed["attributes"]
    operators = parsed["operators"]
    max_depth = parsed["max_depth"]

    def walk(node, level):
        if level > max_depth:
            _fail()
        kind = node[0]
        if kind == "not":
            walk(node[1], level + 1)
            return
        if kind in ("and", "or"):
            walk(node[1], level + 1)
            walk(node[2], level + 1)
            return
        name, operator = node[1], node[2]
        if name not in allowed:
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
        equal = (value is True) == (operand == "true")
        return equal if operator == "eq" else not equal
    if not isinstance(value, str):
        return False
    # All string comparisons are case-sensitive: no case folding anywhere.
    if operator == "eq":
        return value == operand
    if operator == "ne":
        return value != operand
    if operator == "co":
        # Plain substring containment; neither side is truncated.
        return operand in value
    if operator == "sw":
        return value.startswith(operand)
    return False


def match_records(authorized, records, tenant):
    """Apply the filter to records of one tenant only.

    The tenant scope is imposed by the server from its context, never inferred
    from the filter text.  The supplied batch is expected to belong to a single
    tenant; if any record carries a different tenant the whole batch is refused
    (``skipped``/``tenant``) rather than partially sampled.
    """
    if authorized.get("state") != "authorized":
        return authorized
    entries = _items(records, 0, MAX_RECORDS)
    scope = _text(tenant, 32, 2)
    scoped = []
    for item in entries:
        record = _object(item, ("id", "tenant"), ("userName", "active", "role", "displayName"))
        _text(record["id"], 32, 2)
        _text(record["tenant"], 32, 2)
        if record["tenant"] != scope:
            return _skip("match", "tenant")
        scoped.append(record)
    matches = [record["id"] for record in scoped if _match(authorized["tree"], record)]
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
    """Return one bounded page of the matched identifiers.

    Both ``start`` (1-based) and ``count`` must lie in their closed intervals.
    An out-of-range request raises instead of being truncated.
    """
    if matched.get("state") != "matched":
        return matched
    first = _int(start, 1, max(matched["total"], 1))
    size = _int(count, 1, matched["max_results"])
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
    """Drive parse, lex, tree, authorize, match and page in order.

    Each stage's rejection is reported as an envelope carrying the stage prefix
    traversed so far and a machine-readable reason.
    """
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
