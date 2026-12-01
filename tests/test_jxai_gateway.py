import json
import io
import socket
import unittest

from jxai_gateway import JXAIAPIHandler, parse_json_object


class HeaderMap(dict):
    def get_all(self, key, default=None):
        values = [value for name, value in self.items() if name.lower() == key.lower()]
        return values if values else default


def post_request(body, content_length=None, path="/v1/chat/completions"):
    handler = JXAIAPIHandler.__new__(JXAIAPIHandler)
    handler.path = path
    handler.headers = HeaderMap({
        "Content-Length": str(len(body) if content_length is None else content_length)
    })
    handler.rfile = io.BytesIO(body)
    handler._require_auth = lambda: True
    handler.responses = []
    handler._send_json = lambda status, data: handler.responses.append((status, data))
    handler.do_POST()
    return handler.responses


class ParseJsonObjectTests(unittest.TestCase):
    def test_accepts_object_body(self):
        self.assertEqual(parse_json_object(b'{"stream":false,"model":"tiny"}'), {
            "stream": False,
            "model": "tiny",
        })

    def test_rejects_valid_non_object_json(self):
        for body in (b"[]", b"null", b'"text"', b"17", b"true"):
            with self.subTest(body=body):
                with self.assertRaises(TypeError):
                    parse_json_object(body)

    def test_rejects_malformed_or_non_utf8_json(self):
        for body in (b"{", b"not json", b"\xff", b"{\"value\":NaN}"):
            with self.subTest(body=body):
                with self.assertRaises((ValueError, UnicodeDecodeError, RecursionError)):
                    parse_json_object(body)

    def test_rejects_deeply_nested_non_object_json(self):
        deeply_nested = b"[" * 100_000 + b"0" + b"]" * 100_000
        # Python versions may decode nested arrays iteratively or hit their recursion limit.
        with self.assertRaises((TypeError, RecursionError)):
            parse_json_object(deeply_nested)

    def test_handler_returns_400_for_non_object_json(self):
        for body in (b"[]", b"null", b'"text"', b"17"):
            with self.subTest(body=body):
                [(status, data)] = post_request(body)
                self.assertEqual(status, 400)
                self.assertEqual(data["error"], "json_object_required")

    def test_handler_returns_400_for_malformed_or_truncated_body(self):
        [(status, data)] = post_request(b"{")
        self.assertEqual(status, 400)
        self.assertEqual(data["error"], "invalid_json")

        [(status, data)] = post_request(b"{}", content_length=4)
        self.assertEqual(status, 400)
        self.assertEqual(data["error"], "incomplete_body")

        [(status, data)] = post_request(b"{\"value\":NaN}")
        self.assertEqual(status, 400)
        self.assertEqual(data["error"], "invalid_json")

    def test_handler_rejects_invalid_content_length(self):
        handler = JXAIAPIHandler.__new__(JXAIAPIHandler)
        handler.path = "/v1/chat/completions"
        handler.headers = HeaderMap({"Content-Length": "1.5"})
        handler.rfile = io.BytesIO(b"{}")
        handler._require_auth = lambda: True
        handler.responses = []
        handler._send_json = lambda status, data: handler.responses.append((status, data))
        handler.do_POST()
        [(status, data)] = handler.responses
        self.assertEqual(status, 400)
        self.assertEqual(data["error"], "invalid_content_length")

    def test_handler_rejects_duplicate_lengths_and_transfer_encoding(self):
        handler = JXAIAPIHandler.__new__(JXAIAPIHandler)
        handler.path = "/v1/chat/completions"
        handler.headers = HeaderMap({"Content-Length": "2", "content-length": "2"})
        handler.rfile = io.BytesIO(b"{}")
        handler._require_auth = lambda: True
        handler.responses = []
        handler._send_json = lambda status, data: handler.responses.append((status, data))
        handler.do_POST()
        [(status, data)] = handler.responses
        self.assertEqual(status, 400)
        self.assertEqual(data["error"], "invalid_content_length")

        handler.headers = HeaderMap({"Content-Length": "2", "Transfer-Encoding": "chunked"})
        handler.responses = []
        handler.do_POST()
        [(status, data)] = handler.responses
        self.assertEqual(status, 400)
        self.assertEqual(data["error"], "unsupported_transfer_encoding")

    def test_handler_maps_request_body_timeout_to_408(self):
        class TimedOutBody:
            def read(self, _size):
                raise socket.timeout()

        handler = JXAIAPIHandler.__new__(JXAIAPIHandler)
        handler.path = "/v1/chat/completions"
        handler.headers = HeaderMap({"Content-Length": "2"})
        handler.rfile = TimedOutBody()
        handler._require_auth = lambda: True
        handler.responses = []
        handler._send_json = lambda status, data: handler.responses.append((status, data))
        handler.do_POST()
        [(status, data)] = handler.responses
        self.assertEqual(status, 408)
        self.assertEqual(data["error"], "request_timeout")


if __name__ == "__main__":
    unittest.main()
