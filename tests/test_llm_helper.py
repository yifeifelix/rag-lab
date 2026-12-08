"""Credential-handling checks use fake keys and mocked I/O, not the real Keychain."""
import importlib.machinery
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
from urllib import error

import pytest


loader = importlib.machinery.SourceFileLoader('raglab_llm_helper', str(Path(__file__).parents[1] / 'scripts' / 'llm'))
spec = importlib.util.spec_from_loader(loader.name, loader)
helper = importlib.util.module_from_spec(spec)
loader.exec_module(helper)


def test_keychain_key_is_captured_not_in_command_args(monkeypatch):
    calls = []
    monkeypatch.setattr(helper.sys, 'platform', 'darwin')
    def run(args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(returncode=0, stdout=b'fake-client-secret\n')
    monkeypatch.setattr(helper.subprocess, 'run', run)
    assert helper.read_key('local.test', 'user') == 'fake-client-secret'
    args, options = calls[0]
    assert 'fake-client-secret' not in repr(args)
    assert options['stdout'] == helper.subprocess.PIPE
    assert options['stderr'] == helper.subprocess.DEVNULL


@pytest.mark.parametrize('url', ['https://example.com/v1', 'http://example.com:8317/v1',
                                 'http://127.0.0.1:8317/v1?key=value',
                                 'http://user:pass@127.0.0.1:8317/v1',
                                 'http://127.0.0.1:8317/v0/management'])
def test_rejects_nonlocal_or_credential_bearing_targets(url):
    with pytest.raises(helper.SafeError):
        helper.local_base(url)


def test_success_output_redacts_key(monkeypatch, capsys):
    monkeypatch.setattr(helper, 'read_key', lambda *args: 'fake-client-secret')
    monkeypatch.setattr(helper, 'api_json', lambda *args: {
        'choices': [{'message': {'content': 'Accidental echo: fake-client-secret'}}]})
    monkeypatch.setattr(helper.sys, 'stdin', io.StringIO('hello'))
    assert helper.main(['--account', 'test-user', 'chat', '--model', 'fake-model']) == 0
    result = capsys.readouterr()
    assert 'fake-client-secret' not in result.out + result.err
    assert '[REDACTED]' in result.out


def test_error_body_is_not_exposed(monkeypatch):
    class Opener:
        def open(self, req, **kwargs):
            raise error.HTTPError(req.full_url, 401, 'fake-client-secret', {}, io.BytesIO(b'fake-client-secret'))
    monkeypatch.setattr(helper.request, 'build_opener', lambda *args: Opener())
    with pytest.raises(helper.SafeError) as caught:
        helper.api_json('http://127.0.0.1:8317/v1', '/models', 'fake-client-secret')
    assert str(caught.value) == 'CLIProxyAPI returned HTTP 401'
    assert helper.NoRedirect().redirect_request(None, None, 302, '', {}, 'https://example.com') is None


def test_setup_uses_interactive_prompt_not_a_password_argument(monkeypatch):
    calls = []
    monkeypatch.setattr(helper.sys, 'platform', 'darwin')
    monkeypatch.setattr(helper.sys, 'stdin', SimpleNamespace(isatty=lambda: True))
    class ReplacedProcess(Exception):
        pass
    def execv(binary, args):
        calls.append((binary, args))
        raise ReplacedProcess
    monkeypatch.setattr(helper.os, 'execv', execv)
    with pytest.raises(ReplacedProcess):
        helper.main(['--account', 'test-user', 'setup'])
    assert calls[0][1][-1] == '-w'
    assert calls[0][1][calls[0][1].index('-a') + 1] == 'test-user'
    assert '-A' not in calls[0][1]


def test_network_failure_does_not_leak_exception_text(monkeypatch):
    class Opener:
        def open(self, req, **kwargs):
            raise error.URLError('accidental fake-client-secret')
    monkeypatch.setattr(helper.request, 'build_opener', lambda *args: Opener())
    with pytest.raises(helper.SafeError) as caught:
        helper.api_json('http://127.0.0.1:8317/v1', '/models', 'fake-client-secret')
    assert 'fake-client-secret' not in str(caught.value)


def test_unknown_user_gives_a_clear_error(monkeypatch, capsys):
    # Containers often run as a uid with no passwd entry; getuser() then raises KeyError.
    def no_user():
        raise KeyError('getpwuid(): uid not found')
    monkeypatch.setattr(helper.getpass, 'getuser', no_user)
    assert helper.main(['models']) == 1
    assert 'pass --account' in capsys.readouterr().err
