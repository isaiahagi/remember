import json

from remember import Memory
from remember.extract import heuristic_extract, parse_llm_output
from conftest import FakeLLM


def texts(ex):
    return [c.text for c in ex.candidates]


def test_heuristic_basic_facts():
    ex = heuristic_extract("Hi! My name is Ada Lovelace. I live in London. I love playing chess. What time is it?")
    t = texts(ex)
    assert "The user's name is Ada Lovelace." in t
    assert "The user lives in London." in t
    assert any("loves playing chess" in x for x in t)
    assert len(t) == 3


def test_heuristic_remember_command_and_questions():
    assert texts(heuristic_extract("Remember that the deploy key rotates on Fridays")) == ["the deploy key rotates on Fridays"]
    assert texts(heuristic_extract("Do I live in Paris?")) == []
    assert texts(heuristic_extract("The weather is nice")) == []


def test_parse_llm_output_tolerates_junk():
    raw = 'Sure! ```json\n{"memories":[{"text":"The user owns a cat","kind":"bogus","importance":7,"replaces":"abc"},' \
          '"short",{"text":"x"}],"forget":["abc","nope"]}\n``` hope that helps'
    ex = parse_llm_output(raw, {"abc"})
    assert len(ex.candidates) == 2 and ex.candidates[0].kind == "fact"
    assert ex.candidates[0].importance == 1.0 and ex.candidates[0].replaces == "abc"
    assert ex.forget == ["abc"]
    assert parse_llm_output("no json at all", set()).candidates == []
    assert parse_llm_output("{broken", set()).candidates == []
    assert parse_llm_output("[1,2]", set()).candidates == []


def test_observe_heuristic_updates_slot_instead_of_duplicating(mem):
    mem.observe("I live in Paris")
    ev = mem.observe("Actually I live in Berlin now")
    assert ev[0]["action"] == "updated"
    contents = [m.content for m in mem.list()]
    assert contents == ["The user lives in Berlin now."]


def test_observe_duplicate_is_not_stored_twice(mem):
    mem.observe("My name is Sam")
    assert mem.observe("My name is Sam")[0]["action"] == "duplicate"
    assert mem.store.count() == 1


def test_observe_accepts_message_lists_and_only_reads_user_turns(mem):
    mem.observe([{"role": "assistant", "content": "My name is Robo"},
                 {"role": "user", "content": [{"type": "text", "text": "My name is Sam"}]}])
    assert [m.content for m in mem.list()] == ["The user's name is Sam."]


def test_observe_with_llm_extracts_and_replaces(tmp_path):
    llm = FakeLLM()
    with Memory(str(tmp_path / "l.db"), llm=llm, extract_model="m") as mem:
        old = mem.add("The user works at Initech", importance=0.6)
        llm.reply = json.dumps({"memories": [{"text": "The user works at Globex", "importance": 0.7,
                                              "replaces": old.id}], "forget": []})
        ev = mem.observe("I just switched jobs, I'm at Globex now", source="qwen")
        assert ev[0]["action"] == "updated"
        assert mem.get(old.id).content == "The user works at Globex"
        # the extractor saw the related existing memory (with its id) in the prompt
        assert old.id in llm.chat_calls[-1][1]["content"]


def test_observe_llm_forget(tmp_path):
    llm = FakeLLM()
    with Memory(str(tmp_path / "l.db"), llm=llm, extract_model="m") as mem:
        it = mem.add("The user's secret code is 1234")
        llm.reply = json.dumps({"memories": [], "forget": [it.id]})
        ev = mem.observe("forget my secret code")
        assert ev[0]["action"] == "deleted" and mem.get(it.id) is None


def test_observe_llm_cannot_touch_other_namespaces(tmp_path):
    llm = FakeLLM()
    with Memory(str(tmp_path / "l.db"), llm=llm, extract_model="m") as mem:
        other = mem.add("bob's private fact about kayaks", namespace="bob")
        llm.reply = json.dumps({"memories": [], "forget": [other.id]})
        mem.observe("kayaks", namespace="alice")
        assert mem.get(other.id) is not None


def test_observe_falls_back_to_heuristics_when_llm_down(tmp_path):
    with Memory(str(tmp_path / "l.db"), llm=FakeLLM(fail=True), extract_model="m") as mem:
        mem.observe("My name is Sam")
        assert [m.content for m in mem.list()] == ["The user's name is Sam."]


def test_observe_off(tmp_path):
    with Memory(str(tmp_path / "o.db"), extract="off") as mem:
        assert mem.observe("My name is Sam") == []


import pytest


@pytest.mark.parametrize("said,expected", [
    ("My birthday is March 3rd", "The user's birthday is March 3rd."),
    ("My dog is named Rex", "The user's dog is named Rex."),
    ("my Wife is called Anna", "The user's wife is named Anna."),
    ("I'm vegetarian", "The user is vegetarian."),
    ("I don't eat shellfish", "The user does not eat shellfish."),
    ("I speak English and Spanish", "The user speaks English and Spanish."),
    ("I'm learning Rust", "The user is learning Rust."),
    ("I use Obsidian for notes", "The user uses Obsidian for notes."),
])
def test_more_heuristic_rules(said, expected):
    assert texts(heuristic_extract(said)) == [expected]


def test_heuristic_ignores_look_alikes():
    for s in ["My dog is very cute", "I'm a bit tired", "Should I speak to her?", "I use it daily"]:
        assert texts(heuristic_extract(s)) == [], s


def test_birthday_slot_is_replaced_not_duplicated(mem):
    mem.observe("My birthday is May 1")
    mem.observe("Sorry, my birthday is May 2")
    assert [m.content for m in mem.list()] == ["The user's birthday is May 2."]


def test_rules_fill_in_what_the_llm_missed_without_duplicating(tmp_path):
    llm = FakeLLM(reply=json.dumps({"memories": [{"text": "The user is named Sam"}], "forget": []}))
    with Memory(str(tmp_path / "u.db"), llm=llm, extract_model="m") as mem:
        mem.observe("My name is Sam and my dog is named Rex")
        contents = sorted(m.content for m in mem.list())
        assert contents == ["The user is named Sam", "The user's dog is named Rex."]   # name not stored twice
