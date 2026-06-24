import pytest

from learn_infer import GREETING, main


def test_main_writes_greeting_when_invoked(capsys: pytest.CaptureFixture[str]) -> None:
    main()

    captured = capsys.readouterr()
    assert captured.out == f"{GREETING}\n"
    assert captured.err == ""
