"""The fingerprints and copies that stand in for a structural comparison and a deep copy."""

import sys
from copy import deepcopy

import pytest

from loops_cookbook.llm.client import _same_declarations, _same_render_input
from loops_cookbook.llm.structure import fingerprint, json_fingerprint, plain_copy


class Label(str):
    pass


class Record(dict):
    pass


def _declaration(**changes):
    return {
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}},
            **changes,
        },
    }


NAN = float("nan")
SHARED = {"type": "object"}

# Pairs of tool lists, with the verdict of the structural comparison that fingerprints replace.
PAIRS = [
    ([_declaration()], [_declaration()]),
    ([_declaration()], [_declaration(name="other")]),
    ([_declaration(default=1)], [_declaration(default=1.0)]),
    ([_declaration(default=1)], [_declaration(default=True)]),
    ([_declaration(default=0.0)], [_declaration(default=-0.0)]),
    ([_declaration(default=NAN)], [_declaration(default=float("nan"))]),
    ([_declaration(default=[1, 2])], [_declaration(default=(1, 2))]),
    ([_declaration(default=[1, 2])], [_declaration(default=[2, 1])]),
    ([_declaration(a=1, b=2)], [_declaration(b=2, a=1)]),
    ([_declaration(default=Label("x"))], [_declaration(default="x")]),
    ([_declaration(default=Label("x"))], [_declaration(default=Label("x"))]),
    ([_declaration(default=Record(a=1))], [_declaration(default=Record(a=1))]),
    ([_declaration(default={1: "a"})], [_declaration(default={"1": "a"})]),
    ([_declaration(default={1: "a"})], [_declaration(default={1: "a"})]),
    ([_declaration(default=b"x")], [_declaration(default=b"x")]),
    ([_declaration(default={1, 2})], [_declaration(default={1, 2})]),
    (
        [_declaration(a=SHARED, b=SHARED)],
        [_declaration(a={"type": "object"}, b={"type": "object"})],
    ),
    (
        [_declaration(default=sys.intern("same-text"))],
        [_declaration(default="same-" + "text")],
    ),
    ([_declaration(), _declaration(name="b")], [_declaration(name="b"), _declaration()]),
    ([_declaration()], [_declaration(), _declaration()]),
    ([], []),
]


@pytest.mark.parametrize(("left", "right"), PAIRS)
def test_declarations_are_the_same_exactly_when_the_structural_comparison_says_so(left, right):
    """The fingerprint path and the structural comparison agree on every pair."""
    decided = _same_declarations(left, json_fingerprint(left), right, json_fingerprint(right))
    assert decided is _same_render_input(left, right)


@pytest.mark.parametrize(
    "value", [Label("x"), Record(a=1), {"a": Label("x")}, [Record()], object()]
)
def test_a_subclass_or_an_arbitrary_object_is_never_fingerprinted(value):
    assert fingerprint(value) is None


@pytest.mark.parametrize("value", [b"x", {1, 2}, frozenset({1}), 1j])
def test_a_value_that_json_cannot_write_is_fingerprinted_only_for_the_transcript(value):
    """Only declarations that JSON writes are compared by fingerprint."""
    assert fingerprint(value) is not None
    assert json_fingerprint(value) is None


def test_a_fingerprint_does_not_depend_on_which_objects_are_shared_or_interned():
    shared = {"k": "v"}
    assert fingerprint([shared, shared]) == fingerprint([{"k": "v"}, {"k": "v"}])
    assert fingerprint(sys.intern("abc-1")) == fingerprint("abc-" + str(1))


@pytest.mark.parametrize(
    "value",
    [
        {"a": [1, 2.5, None, True, "é\ud800"], "b": ({"c": b"x"},)},
        [],
        {"nested": {"deep": [[[1]], {"x": -0.0}]}},
        {"label": Label("x"), "record": Record(a=[1])},
        {"set": {1, 2}},
    ],
)
def test_a_plain_copy_is_what_deepcopy_would_make(value):
    """The copy has the same types, order and values as a deep copy."""
    copied = plain_copy(value)
    assert repr(copied) == repr(deepcopy(value))
    assert type(copied) is type(value)


def test_a_plain_copy_shares_nothing_with_the_original():
    value = {"a": [1, {"b": [2]}]}
    copied = plain_copy(value)
    copied["a"][1]["b"].append(3)
    assert value == {"a": [1, {"b": [2]}]}
