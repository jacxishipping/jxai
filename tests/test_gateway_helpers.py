import unittest
import io
import socket
from unittest.mock import patch
from urllib.error import URLError

import jxai_gateway


class GatewayConfigurationTests(unittest.TestCase):
    def test_upstream_timeout_is_positive(self):
        self.assertGreater(jxai_gateway.UPSTREAM_TIMEOUT_SEC, 0)

    def test_upstream_request_uses_configured_timeout(self):
        handler = jxai_gateway.JXAIAPIHandler.__new__(jxai_gateway.JXAIAPIHandler)
        with patch("jxai_gateway.urlopen", side_effect=URLError("offline")) as open_url:
            status, _ = handler._proxy_to_ollama("/api/tags")
        self.assertEqual(status, 503)
        self.assertEqual(open_url.call_args.kwargs["timeout"], jxai_gateway.UPSTREAM_TIMEOUT_SEC)

    def test_upstream_timeout_maps_to_gateway_timeout(self):
        handler = jxai_gateway.JXAIAPIHandler.__new__(jxai_gateway.JXAIAPIHandler)
        with patch("jxai_gateway.urlopen", side_effect=URLError(socket.timeout("late"))):
            status, data = handler._proxy_to_ollama("/api/tags")
        self.assertEqual(status, 504)
        self.assertIn("timed out", data["error"])

    def test_stream_timeout_emits_sse_error_after_headers(self):
        class Stream:
            def __init__(self):
                self.lines = iter([b'{"message":{"content":"hi"},"done":false}\n'])

            def readline(self):
                try:
                    return next(self.lines)
                except StopIteration:
                    raise socket.timeout()

        handler = jxai_gateway.JXAIAPIHandler.__new__(jxai_gateway.JXAIAPIHandler)
        handler.headers = {}
        handler.wfile = io.BytesIO()
        handler._set_cors = lambda: None
        handler.send_response = lambda _status: None
        handler.send_header = lambda _name, _value: None
        handler.end_headers = lambda: None
        handler._send_json = lambda *_args: self.fail("must not send JSON after SSE headers")
        with patch("jxai_gateway.urlopen", return_value=Stream()):
            handler._proxy_stream_to_ollama("/api/chat", b"{}")
        output = handler.wfile.getvalue().decode("utf-8")
        self.assertIn('"type": "upstream_error"', output)
        self.assertIn("data: [DONE]", output)

    def test_server_uses_threading_http_server(self):
        self.assertTrue(issubclass(jxai_gateway.GatewayHTTPServer,
                                   jxai_gateway.ThreadingHTTPServer))
        self.assertTrue(jxai_gateway.GatewayHTTPServer.daemon_threads)


if __name__ == "__main__":
    unittest.main()
