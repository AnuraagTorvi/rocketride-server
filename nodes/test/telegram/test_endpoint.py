# =============================================================================
# MIT License
# Copyright (c) 2026 Aparavi Software AG
# =============================================================================

"""Unit tests for telegram IEndpoint._run() — dual-mode shared-server contract.

Pins the contract for the source node's two delivery modes:

- Webhook mode: register `/telegram/webhook` POST route on the shared
  server; set state.target; drive _startup; block on shutdown event.
- Polling mode: don't register an HTTP route; set state.target; drive
  _startup (which spawns the polling background task); block on
  shutdown event.

Both modes: NOT constructing a new WebServer, NOT calling .use('data')
(the shared server's `data` module is eager-loaded by node.py).
"""

import asyncio
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

NODES_SRC = Path(__file__).parent.parent.parent / 'src' / 'nodes'
if str(NODES_SRC) not in sys.path:
    sys.path.insert(0, str(NODES_SRC))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_endpoint(mode: str = 'polling', webhook_url: str = ''):
    """Build a telegram IEndpoint bypassing __init__.

    Patches ``_get_telegram_config`` so we control mode / token / URL
    without touching the engine's serviceConfig machinery.
    """
    from telegram.IEndpoint import IEndpoint  # noqa: E402

    ep = IEndpoint.__new__(IEndpoint)
    ep.target = MagicMock(name='target-endpoint')
    ep.endpoint = MagicMock(name='endpoint')
    ep._get_telegram_config = MagicMock(
        return_value={
            'botToken': 'test-token-abcdef',
            'mode': mode,
            'webhookUrl': webhook_url,
        }
    )
    # Webhook handler stub so add_route() captures it without error.
    ep._webhook_handler = MagicMock(name='_webhook_handler')
    return ep


def _shared_server_mock():
    """A shared WebServer mock with the attribute surface telegram touches."""
    shared = MagicMock(name='shared-WebServer')
    shared.app.state = MagicMock(name='app.state')
    return shared


def _scheduled(coro, loop):
    """Stand-in for ``asyncio.run_coroutine_threadsafe``: the lifespan hook is recorded, not run.

    The endpoint hands over a coroutine object (``_startup()``, ``_shutdown()``).
    A stub that only returned a future left it to be collected unawaited, which
    Python reports as "coroutine ... was never awaited". Closing it says the
    hook was deliberately not run.
    """
    coro.close()
    return MagicMock(result=MagicMock(return_value=None))


def _make_awaitable(value):
    """Wrap a plain value in an already-resolved awaitable.

    Used to stub `async def` methods (e.g. `_setup_webhook`) on a MagicMock
    so `await ep._setup_webhook()` resolves to the chosen value without
    spinning up a real coroutine.
    """

    async def _coro():
        return value

    return _coro()


# ---------------------------------------------------------------------------
# Shared-server path: WEBHOOK mode
# ---------------------------------------------------------------------------


def test_webhook_mode_registers_add_route_on_shared_server():
    """Webhook mode adds the /telegram/webhook POST route to the shared server."""
    ep = _make_endpoint(mode='webhook', webhook_url='https://example.com/telegram/webhook')
    shared = _shared_server_mock()
    pre_set_event = threading.Event()
    pre_set_event.set()

    with (
        patch('ai.node.shared_web_server', shared),
        patch('telegram.IEndpoint.threading.Event', return_value=pre_set_event),
        patch(
            'telegram.IEndpoint.asyncio.run_coroutine_threadsafe',
            side_effect=_scheduled,
        ),
    ):
        ep._run()

    # add_route called exactly once with the path from the configured URL.
    shared.add_route.assert_called_once()
    call_args = shared.add_route.call_args
    assert call_args.args[0] == '/telegram/webhook'
    # public=True for Telegram's POSTs (no auth header)
    assert call_args.kwargs.get('public') is True or (len(call_args.args) >= 4 and call_args.args[3] is True)


def test_webhook_mode_defaults_path_when_webhook_url_is_empty():
    """An empty webhookUrl falls back to the default /telegram/webhook path."""
    ep = _make_endpoint(mode='webhook', webhook_url='')
    shared = _shared_server_mock()
    pre_set_event = threading.Event()
    pre_set_event.set()

    with (
        patch('ai.node.shared_web_server', shared),
        patch('telegram.IEndpoint.threading.Event', return_value=pre_set_event),
        patch(
            'telegram.IEndpoint.asyncio.run_coroutine_threadsafe',
            side_effect=_scheduled,
        ),
    ):
        ep._run()

    assert shared.add_route.call_args.args[0] == '/telegram/webhook'


def test_webhook_mode_sets_target_on_shared_server():
    """Webhook mode writes state.target = self.target."""
    ep = _make_endpoint(mode='webhook', webhook_url='https://example.com/telegram/webhook')
    shared = _shared_server_mock()
    pre_set_event = threading.Event()
    pre_set_event.set()

    with (
        patch('ai.node.shared_web_server', shared),
        patch('telegram.IEndpoint.threading.Event', return_value=pre_set_event),
        patch(
            'telegram.IEndpoint.asyncio.run_coroutine_threadsafe',
            side_effect=_scheduled,
        ),
    ):
        ep._run()

    assert shared.app.state.target is ep.target


# ---------------------------------------------------------------------------
# Shared-server path: POLLING mode
# ---------------------------------------------------------------------------


def test_polling_mode_does_not_call_add_route():
    """Polling mode is outbound only — no HTTP route registration."""
    ep = _make_endpoint(mode='polling')
    shared = _shared_server_mock()
    pre_set_event = threading.Event()
    pre_set_event.set()

    with (
        patch('ai.node.shared_web_server', shared),
        patch('telegram.IEndpoint.threading.Event', return_value=pre_set_event),
        patch(
            'telegram.IEndpoint.asyncio.run_coroutine_threadsafe',
            side_effect=_scheduled,
        ),
    ):
        ep._run()

    shared.add_route.assert_not_called()


def test_polling_mode_sets_target_on_shared_server():
    """Polling mode still sets state.target so data flows route correctly."""
    ep = _make_endpoint(mode='polling')
    shared = _shared_server_mock()
    pre_set_event = threading.Event()
    pre_set_event.set()

    with (
        patch('ai.node.shared_web_server', shared),
        patch('telegram.IEndpoint.threading.Event', return_value=pre_set_event),
        patch(
            'telegram.IEndpoint.asyncio.run_coroutine_threadsafe',
            side_effect=_scheduled,
        ),
    ):
        ep._run()

    assert shared.app.state.target is ep.target


# ---------------------------------------------------------------------------
# Shared-server path: blocking + lifespan
# ---------------------------------------------------------------------------


def test_run_blocks_until_shutdown_event_in_polling_mode():
    """_run() must not return until self._shutdown_event is set (polling mode)."""
    ep = _make_endpoint(mode='polling')
    shared = _shared_server_mock()
    real_event = threading.Event()
    returned = []

    def call_run():
        with (
            patch('ai.node.shared_web_server', shared),
            patch('telegram.IEndpoint.threading.Event', return_value=real_event),
            patch(
                'telegram.IEndpoint.asyncio.run_coroutine_threadsafe',
                side_effect=_scheduled,
            ),
        ):
            ep._run()
        returned.append('done')

    t = threading.Thread(target=call_run, daemon=True)
    t.start()
    t.join(timeout=0.2)
    assert returned == [], '_run() returned before _shutdown_event was set'

    real_event.set()
    t.join(timeout=2.0)
    assert returned == ['done']


def test_run_drives_startup_and_shutdown_callbacks_in_shared_path():
    """Lifespan hooks scheduled on server_loop (the shared daemon-thread loop)."""
    ep = _make_endpoint(mode='polling')
    shared = _shared_server_mock()
    pre_set_event = threading.Event()
    pre_set_event.set()

    with (
        patch('ai.node.shared_web_server', shared),
        patch('telegram.IEndpoint.threading.Event', return_value=pre_set_event),
        patch(
            'telegram.IEndpoint.asyncio.run_coroutine_threadsafe',
            side_effect=_scheduled,
        ) as schedule_mock,
    ):
        ep._run()

    # Scheduled twice — once for _startup, once for _shutdown — both on server_loop.
    assert schedule_mock.call_count == 2, (
        f'expected run_coroutine_threadsafe to schedule both lifespan hooks; got {schedule_mock.call_count} call(s)'
    )


# ---------------------------------------------------------------------------
# `_startup` soft-fail paths must raise (CodeRabbit review #4313515126)
#
# `_startup()` previously returned normally for fatal startup conditions like
# a missing bot token or a failed webhook registration. That left the source
# thread blocking on `_shutdown_event.wait()` with no active Telegram session
# and no failure surfaced to the engine. These tests pin the new contract:
# fatal startup states raise so `_run`'s existing try/except re-raises out
# of the source-node thread.
# ---------------------------------------------------------------------------


def test_startup_raises_when_bot_token_missing():
    """_startup must raise for the missing-token soft-fail path."""
    ep = _make_endpoint(mode='polling')
    ep._bot_token = ''
    ep._mode = 'polling'
    ep._webhook_url = ''

    with pytest.raises(RuntimeError, match='bot token'):
        asyncio.run(ep._startup())


def test_startup_raises_when_webhook_setup_fails(monkeypatch):
    """_startup must raise when _setup_webhook returns False (webhook mode).

    `_startup` does `import aiohttp` then `aiohttp.ClientSession()` BEFORE
    reaching the webhook check we want to exercise. In production the import
    resolves because `IGlobal.beginGlobal()` ran `depends(requirements.txt)`
    first and pip-installed `aiohttp`. Unit tests bypass that lifecycle, and
    the broader test framework intentionally mocks `depends` to a `MagicMock`
    in `test_contracts.py::mock_engine_libs` — so even calling `beginGlobal`
    from a fixture is a no-op. The test doesn't actually need real aiohttp:
    `_setup_webhook` is stubbed to return False, so the session is never used.
    Stubbing `sys.modules['aiohttp']` for the test's duration lets the
    function reach the webhook-failure branch under test. Same pattern
    `test_contracts.py:579-580` uses for other engine dependencies.
    """
    session = _Session(None)
    aiohttp = MagicMock(name='aiohttp-stub')
    aiohttp.ClientSession.return_value = session
    monkeypatch.setitem(sys.modules, 'aiohttp', aiohttp)

    ep = _make_endpoint(mode='webhook', webhook_url='https://example.com/telegram/webhook')
    ep._bot_token = 'test-token'
    ep._mode = 'webhook'
    ep._webhook_url = 'https://example.com/telegram/webhook'
    ep._check_token = MagicMock(side_effect=lambda aiohttp: _make_awaitable(None))
    ep._setup_webhook = MagicMock(return_value=_make_awaitable(False))

    with pytest.raises(RuntimeError, match='webhook'):
        asyncio.run(ep._startup())
    assert session.closed


# ---------------------------------------------------------------------------
# No shared server: the guard
# ---------------------------------------------------------------------------


def test_run_raises_named_error_when_no_shared_server():
    """No shared server → an error naming the cause, never a bare AttributeError.

    The shared server exists only when node.py was the process entry point with
    `--data_port`. Telegram registers `state.target` on it, so without it `_run()`
    would die on "'NoneType' object has no attribute 'app'" out of scanObjects.
    """
    ep = _make_endpoint(mode='polling')

    with patch('ai.node.shared_web_server', None):
        with pytest.raises(RuntimeError, match='data_port'):
            ep._run()


def test_run_guard_fires_in_webhook_mode_too():
    """Webhook mode needs the server even more (it registers a POST route)."""
    ep = _make_endpoint(mode='webhook', webhook_url='https://example.com/telegram/webhook')

    with patch('ai.node.shared_web_server', None):
        with pytest.raises(RuntimeError, match='telegram'):
            ep._run()


def test_run_does_not_start_waiting_when_guard_fails():
    """The guard must fire before the shutdown-event wait, or the task hangs forever."""
    ep = _make_endpoint(mode='polling')
    never_set = threading.Event()

    with (
        patch('ai.node.shared_web_server', None),
        patch('telegram.IEndpoint.threading.Event', return_value=never_set) as event_ctor,
    ):
        with pytest.raises(RuntimeError):
            ep._run()

    event_ctor.assert_not_called()


# ---------------------------------------------------------------------------
# Start checks the bot token (getMe)
# ---------------------------------------------------------------------------


class _ClientError(Exception):
    """Stand-in for ``aiohttp.ClientError``."""


class _Session:
    """aiohttp session stand-in: getMe answers ``reply``, or raises it when it is an exception."""

    def __init__(self, reply):
        self.reply = reply
        self.urls = []
        self.closed = False

    async def close(self):
        self.closed = True

    def get(self, url, **kwargs):
        self.urls.append(url)
        session = self

        class _Response:
            async def __aenter__(self):
                if isinstance(session.reply, BaseException):
                    raise session.reply
                return self

            async def __aexit__(self, *exc):
                return False

            async def json(self):
                return session.reply

        return _Response()


def _start_polling(monkeypatch, reply):
    """Run ``_startup`` in polling mode against a getMe that answers ``reply``; returns the endpoint and session."""
    session = _Session(reply)
    aiohttp = MagicMock(name='aiohttp-stub', ClientError=_ClientError)
    aiohttp.ClientSession.return_value = session
    monkeypatch.setitem(sys.modules, 'aiohttp', aiohttp)
    ep = _make_endpoint(mode='polling')
    ep._bot_token = 'test-token-abcdef'
    ep._mode = 'polling'
    ep._webhook_url = ''
    ep._clear_webhook = MagicMock(side_effect=lambda: _make_awaitable(None))
    ep._poll_loop = MagicMock(side_effect=lambda: _make_awaitable(None))
    return ep, session


def test_startup_fails_when_telegram_rejects_the_token(monkeypatch):
    ep, session = _start_polling(monkeypatch, {'ok': False, 'error_code': 401, 'description': 'Unauthorized'})
    with patch('telegram.IEndpoint.monitorStatus') as status:
        with pytest.raises(RuntimeError, match=r'rejected the bot token \(Unauthorized\)'):
            asyncio.run(ep._startup())
    assert session.urls == ['https://api.telegram.org/bottest-token-abcdef/getMe']
    assert status.call_args.args[0] == 'Telegram Bot: bot token rejected (Unauthorized)'
    ep._poll_loop.assert_not_called()


def test_a_rejected_start_closes_its_http_session(monkeypatch):
    ep, session = _start_polling(monkeypatch, {'ok': False, 'error_code': 401, 'description': 'Unauthorized'})
    with patch('telegram.IEndpoint.monitorStatus'), pytest.raises(RuntimeError):
        asyncio.run(ep._startup())
    assert session.closed
    assert ep._http_session is None


def test_startup_warns_and_polls_when_telegram_is_rate_limited(monkeypatch):
    # A 429 or 5xx from getMe says nothing about the token
    busy = {'ok': False, 'error_code': 429, 'description': 'Too Many Requests: retry after 5'}
    ep, _ = _start_polling(monkeypatch, busy)
    with patch('telegram.IEndpoint.warning') as warn, patch('telegram.IEndpoint.monitorStatus') as status:
        asyncio.run(ep._startup())
    assert 'Too Many Requests' in warn.call_args.args[0]
    assert status.call_args.args[0] == 'Telegram Bot ready - waiting for messages'


def test_startup_reports_ready_when_telegram_accepts_the_token(monkeypatch):
    ep, _ = _start_polling(monkeypatch, {'ok': True, 'result': {'id': 1, 'is_bot': True}})
    with patch('telegram.IEndpoint.monitorStatus') as status:
        asyncio.run(ep._startup())
    assert status.call_args.args[0] == 'Telegram Bot ready - waiting for messages'


def test_startup_warns_and_polls_when_telegram_is_unreachable(monkeypatch):
    ep, _ = _start_polling(monkeypatch, _ClientError('connection refused'))
    with patch('telegram.IEndpoint.warning') as warn, patch('telegram.IEndpoint.monitorStatus') as status:
        asyncio.run(ep._startup())
    assert 'connection refused' in warn.call_args.args[0]
    assert status.call_args.args[0] == 'Telegram Bot ready - waiting for messages'


def test_startup_warning_never_shows_the_bot_token(monkeypatch):
    # aiohttp's response errors quote the request URL, which holds the token
    ep, _ = _start_polling(monkeypatch, _ClientError("502, url='https://api.telegram.org/bottest-token-abcdef/getMe'"))
    with patch('telegram.IEndpoint.warning') as warn, patch('telegram.IEndpoint.monitorStatus'):
        asyncio.run(ep._startup())
    assert 'test-token-abcdef' not in warn.call_args.args[0]
    assert '/bot<bot token>/getMe' in warn.call_args.args[0]


def test_startup_warning_names_a_timeout_that_has_no_message(monkeypatch):
    ep, _ = _start_polling(monkeypatch, asyncio.TimeoutError())
    with patch('telegram.IEndpoint.warning') as warn, patch('telegram.IEndpoint.monitorStatus'):
        asyncio.run(ep._startup())
    assert warn.call_args.args[0] == 'Telegram: could not check the bot token (getMe): TimeoutError'


# ---------------------------------------------------------------------------
# Poll loop: a failure while running is shown, once, until a poll succeeds
# ---------------------------------------------------------------------------


def _poll(monkeypatch, replies):
    """Run ``_poll_loop`` over getUpdates ``replies`` (then cancel); returns the warning and status mocks."""
    session = _Session(None)
    pending = list(replies)

    def get(url, **kwargs):
        session.reply = pending.pop(0) if pending else asyncio.CancelledError()
        return _Session.get(session, url, **kwargs)

    session.get = get
    monkeypatch.setitem(sys.modules, 'aiohttp', MagicMock(name='aiohttp-stub'))
    ep = _make_endpoint(mode='polling')
    ep._bot_token = 'test-token-abcdef'
    ep._http_session = session

    async def no_sleep(_seconds):
        return None

    with (
        patch('telegram.IEndpoint.asyncio.sleep', no_sleep),
        patch('telegram.IEndpoint.warning') as warn,
        patch('telegram.IEndpoint.monitorStatus') as status,
    ):
        asyncio.run(ep._poll_loop())
    return warn, status


def test_poll_shows_a_token_revoked_while_running_once_and_its_recovery(monkeypatch):
    refused = {'ok': False, 'error_code': 401, 'description': 'Unauthorized'}
    warn, status = _poll(monkeypatch, [{'ok': True, 'result': []}, refused, refused, {'ok': True, 'result': []}])
    assert [c.args[0] for c in warn.call_args_list] == ['Telegram: getUpdates refused (Unauthorized)']
    assert [c.args[0] for c in status.call_args_list] == [
        'Telegram Bot: getUpdates refused (Unauthorized)',
        'Telegram Bot ready - waiting for messages',
    ]


def test_poll_shows_a_network_error_without_the_bot_token(monkeypatch):
    warn, status = _poll(monkeypatch, [RuntimeError("url='https://api.telegram.org/bottest-token-abcdef/getUpdates'")])
    assert (
        warn.call_args.args[0] == "Telegram: polling error (url='https://api.telegram.org/bot<bot token>/getUpdates')"
    )
    assert status.call_args.args[0].startswith('Telegram Bot: polling error')
