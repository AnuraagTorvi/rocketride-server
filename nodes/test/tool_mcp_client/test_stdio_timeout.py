"""The stdio MCP client's timeout holds on a quiet server, and a server's stderr never blocks it (#3857).

Real child processes: a server that reads its input and never answers, and one
that writes 1 MB to stderr (far past a pipe's buffer) before each answer. Each
call runs on a watchdog thread, so a client that hangs fails the test instead of
hanging the run; the server is killed afterwards either way.
"""

import os
import subprocess
import sys
import threading
import time
import types

_NODE_SRC = os.path.join(os.path.dirname(__file__), '..', '..', 'src', 'nodes', 'tool_mcp_client')
sys.path.insert(0, _NODE_SRC)

from mcp_stdio_client import McpStdioClient  # noqa: E402

_QUIET_SERVER = 'import sys, time\nsys.stdin.readline()\ntime.sleep(60)\n'

_NOISY_SERVER = """
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if 'id' not in msg:
        continue
    sys.stderr.write('x' * 1_000_000 + '\\n')
    sys.stderr.flush()
    result = {'protocolVersion': '2024-11-05'} if msg['method'] == 'initialize' else {'content': []}
    print(json.dumps({'jsonrpc': '2.0', 'id': msg['id'], 'result': result}), flush=True)
"""


def _thread(fn, *args, name=None, daemon=True):
    started = threading.Thread(target=fn, args=args, name=name, daemon=daemon)
    started.start()
    return started


_PROCESS = types.SimpleNamespace(popen=subprocess.Popen, thread=_thread)


def _run_with_watchdog(client, fn, limit_s):
    """Run ``fn``; return (outcome, seconds). A hang past ``limit_s`` kills the server and returns 'hung'."""
    out = {}

    def target():
        try:
            out['value'] = fn()
        except BaseException as e:  # noqa: BLE001 - the outcome is what is checked
            out['error'] = e

    began = time.monotonic()
    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(limit_s)
    elapsed = time.monotonic() - began
    if worker.is_alive():
        client._proc.kill()
        worker.join(5)
        return 'hung', elapsed
    return out, elapsed


def test_a_server_that_never_answers_times_out():
    client = McpStdioClient(command=sys.executable, args=['-c', _QUIET_SERVER], timeout_s=1.0, process=_PROCESS)
    try:
        outcome, elapsed = _run_with_watchdog(client, client.start, limit_s=5.0)
        assert outcome != 'hung', 'start() blocked past its timeout'
        assert isinstance(outcome.get('error'), TimeoutError)
        assert elapsed < 3.0
    finally:
        client.stop()


def test_a_server_writing_past_the_stderr_pipe_buffer_still_answers():
    client = McpStdioClient(command=sys.executable, args=['-c', _NOISY_SERVER], timeout_s=5.0, process=_PROCESS)
    try:
        outcome, _ = _run_with_watchdog(client, client.start, limit_s=10.0)
        assert outcome != 'hung', 'start() blocked on the server stderr'
        assert 'error' not in outcome, outcome.get('error')

        outcome, _ = _run_with_watchdog(client, lambda: client.call_tool(name='echo', arguments={}), limit_s=10.0)
        assert outcome != 'hung', 'call_tool() blocked on the server stderr'
        assert outcome.get('value') == {'content': []}
    finally:
        client.stop()
