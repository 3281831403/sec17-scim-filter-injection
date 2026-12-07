"""Public acceptance tests for SCIM filter handling."""

from __future__ import annotations

import pytest

from scimfilter import (
    STAGES,
    authorize,
    build_tree,
    compile_schema,
    lex,
    match_records,
    paginate,
    profile,
    run_query,
)

TENANT = "acme"


def schema(**over):
    raw = {
        "resource": "User",
        "attributes": ["userName", "displayName", "active"],
        "operators": ["eq", "ne", "co", "sw", "pr"],
        "max_depth": 2,
        "max_results": 100,
    }
    raw.update(over)
    return {"schema": raw}


def records(**over):
    base = [
        {"id": "u1", "tenant": TENANT, "userName": "alice", "active": True},
        {"id": "u2", "tenant": TENANT, "userName": "bob", "active": False},
    ]
    return base


def parsed(**over):
    return compile_schema(schema(**over))


def lexed(text, **over):
    return lex(parsed(**over), text)


def tree(text, **over):
    return build_tree(lexed(text, **over))


def authorized(text, **over):
    return authorize(tree(text, **over), parsed(**over))


def test_schema_windows_and_vocabulary():
    front = profile()
    assert front["stages"] == list(STAGES)
    assert front["depth"] == [1, 8]
    assert compile_schema(schema(max_depth=8))["max_depth"] == 8
    with pytest.raises(ValueError):
        compile_schema(schema(max_depth=9))
    with pytest.raises(ValueError):
        compile_schema(schema(attributes=["userName", "userName"]))
    with pytest.raises(ValueError):
        compile_schema(schema(resource="Device"))


def test_lexer_decodes_escapes_and_requires_the_closing_quote():
    state = lexed('userName eq "a\\"b"')
    assert state["state"] == "lexed" and state["stages"] == ["parse", "lex"]
    assert state["tokens"][-1] == ("string", 'a"b')

    with pytest.raises(ValueError):
        lexed('userName eq "abc')
    with pytest.raises(ValueError):
        lexed("userName eq \"a\\qb\"")
    with pytest.raises(ValueError):
        lexed("userName @@ \"a\"")


def test_tree_respects_not_precedence_and_grouping():
    state = tree('not active eq "true" and userName eq "alice"')
    assert state["tree"] == ("and", ("not", ("cmp", "active", "eq", "true")), ("cmp", "userName", "eq", "alice"))
    assert state["depth"] == 3

    grouped = tree('(userName eq "alice" or userName eq "bob") and active eq "true"')
    assert grouped["state"] == "tree" and grouped["depth"] == 3

    with pytest.raises(ValueError):
        tree('(userName eq "alice"')
    with pytest.raises(ValueError):
        tree('userName eq "alice")')


def test_authorisation_requires_listed_attributes_and_bounded_depth():
    assert authorized('userName eq "alice"')["state"] == "authorized"
    with pytest.raises(ValueError):
        authorized('USERNAME eq "alice"')
    with pytest.raises(ValueError):
        authorized('displayName eq "x"', attributes=["userName"])

    deep = 'userName eq "a" and userName eq "b" and userName eq "c"'
    with pytest.raises(ValueError):
        authorized(deep)


def test_match_is_tenant_scoped_and_pages_are_bounded():
    state = authorized('userName eq "alice"')
    hit = match_records(state, records(), TENANT)
    assert hit["state"] == "matched" and hit["matches"] == ["u1"]

    other = records()
    other[1]["tenant"] = "other"
    leak = match_records(state, other, TENANT)
    assert leak["state"] == "skipped" and leak["reason"] == "tenant"

    upper = match_records(authorized('userName eq "ALICE"'), records(), TENANT)
    assert upper["matches"] == []

    page = paginate(hit, 1, 10)
    assert page["state"] == "paged" and page["ids"] == ["u1"] and page["stages"] == list(STAGES)
    with pytest.raises(ValueError):
        paginate(hit, 1, 101)

    done = run_query(schema(), 'active eq "true"', records(), TENANT, 1, 10)
    assert done["state"] == "paged" and done["ids"] == ["u1"]