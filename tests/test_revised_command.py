"""The revised command is separate from the proportional build contract."""
from rex3_vegetable_oil_builder.cli import _parser, main


def test_revised_command_accepts_explicit_stage():
    args = _parser().parse_args(['build-revised', '--config', 'inputs.json', '--stage', 'validate'])
    assert args.config == 'inputs.json'
    assert args.stage == 'validate'


def test_revised_command_dispatches_without_legacy_receipt(monkeypatch):
    import rex3_vegetable_oil_builder.revised as revised
    calls = []
    monkeypatch.setattr(revised, 'run', lambda path, stage: calls.append((str(path), stage)))
    assert main(['build-revised', '--config', 'inputs.json', '--stage', 'build']) == 0
    assert calls == [('inputs.json', 'build')]
