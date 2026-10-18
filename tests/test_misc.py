import threading

from sttd.config import Config, load_config
from sttd.inject import KEYMAP
from sttd.ipc import Server, request
from sttd.postprocess import PostProcessor, is_hallucination


def test_spacing_between_commits():
    p = PostProcessor()
    assert p.process("Hello there") == "Hello there"
    assert p.process("how are you?") == " how are you?"
    assert p.process(", and more") == ", and more"  # no space before punctuation
    p.reset()
    assert p.process("fresh") == "fresh"


def test_typographic_characters_become_typeable():
    p = PostProcessor()
    out = p.process("It’s “fine”…")
    assert out == 'It\'s "fine"...'
    assert all(c in KEYMAP for c in out)


def test_replacements_are_word_bounded_and_case_insensitive():
    p = PostProcessor({"k d e": "KDE", "cat": "dog"})
    assert p.process("I use K D E and a cat, not catalog") == "I use KDE and a dog, not catalog"


def test_hallucination_blocklist():
    assert is_hallucination("Thank you.")
    assert is_hallucination("Thanks for watching!")
    assert not is_hallucination("Thank you for the report")


def test_keymap_covers_printable_ascii():
    for code in range(32, 127):
        assert chr(code) in KEYMAP, chr(code)


def test_config_rejects_unknown_keys(tmp_path):
    f = tmp_path / "c.toml"
    f.write_text('modle = "x"\n')
    try:
        load_config(f)
    except ValueError as e:
        assert "modle" in str(e)
    else:
        raise AssertionError("typo in config key must not be silently ignored")
    f.write_text('model = "small.en"\nvocabulary = ["Kubernetes"]\n')
    cfg = load_config(f)
    assert cfg.model == "small.en" and cfg.vocabulary == ["Kubernetes"] and cfg.step_ms == Config().step_ms


def test_ipc_roundtrip(tmp_path):
    path = tmp_path / "s.sock"
    srv = Server(path, lambda line: {"ok": True, "echo": line})
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert request(path, "toggle") == {"ok": True, "echo": "toggle"}
    finally:
        srv.close()
    assert not path.exists()


def test_repetition_loop_is_hallucination():
    assert is_hallucination("Go, go, go, go, go.")
    assert not is_hallucination("go to the store")
    assert not is_hallucination("no no")
