from datetime import timedelta

from earshot import FakeListener, Listener


def test_fake_listener_emits_typed_text():
    listener: Listener = FakeListener(["dbms lab tomorrow 4 pm", "buy milk"])

    utterances = list(listener.listen())

    assert [u.text for u in utterances] == ["dbms lab tomorrow 4 pm", "buy milk"]
    assert {u.source for u in utterances} == {"typed"}
    assert utterances[0].timestamp.utcoffset() == timedelta(0)
