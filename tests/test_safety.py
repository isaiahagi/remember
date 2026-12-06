import pytest

from remember import Memory, SecretDetected
from remember.safety import detect_secret


@pytest.mark.parametrize("text", [
    "my password is hunter22",
    "The API key is sk-abcdefghijklmnop1234",
    "token: ghp_" + "a" * 36,
    "AKIAABCDEFGHIJKLMNOP is the aws key",
    "ssn 123-45-6789",
    "card 4111 1111 1111 1111",
    "-----BEGIN RSA PRIVATE KEY-----",
    "eyJhbGciOiJIUzI1.eyJzdWIiOiIxMjM0.SflKxwRJSMeKKF2QT4",
])
def test_detects_secrets(text):
    assert detect_secret(text)


@pytest.mark.parametrize("text", [
    "The user likes password managers",
    "The user's order number is 1234567890123",     # fails Luhn, not a card
    "The user lives in Berlin",
    "The user is building a 40 level obby game called Skyward Ascent for friends",
])
def test_ignores_normal_text(text):
    assert detect_secret(text) is None


def test_add_refuses_unless_overridden(mem):
    with pytest.raises(SecretDetected):
        mem.add("my password is hunter22")
    assert mem.store.count() == 0
    mem.add("my password is hunter22", allow_secrets=True)
    assert mem.store.count() == 1


def test_observe_skips_secrets_silently(mem):
    ev = mem.observe("Remember that the wifi password is correcthorse99")
    assert ev[0]["action"] == "skipped" and "correcthorse99" not in str(ev)
    assert mem.store.count() == 0
