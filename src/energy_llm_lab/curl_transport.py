from json import dumps
from shutil import which
from subprocess import run
from tempfile import NamedTemporaryFile

import httpx

from .llm_client import OpenAIConfig, RequestPacer

CURL_TIMEOUT_EXIT = 28
CURL_CONNECT_FAILED_EXIT = 7
CURL_HEADERS = ("Authorization", "Content-Type")
CURL_TRANSFER_FORMAT = "\n%{http_code} %{time_appconnect} %{size_upload}"


def _connection_failed_before_request(returncode: int, transfer: list[bytes]) -> bool:
    if returncode not in {CURL_TIMEOUT_EXIT, CURL_CONNECT_FAILED_EXIT} or len(transfer) != 3:
        return False
    status, tls_time, uploaded = transfer
    return status == b"000" and tls_time == b"0.000000" and uploaded == b"0"


class CurlTransport(httpx.BaseTransport):
    """Send a direct HTTP/1.1 request using the system curl and TLS libraries."""

    def __init__(self, config: OpenAIConfig) -> None:
        binary = which("curl")
        if binary is None:
            raise ValueError("The curl transport requires curl on PATH")
        self.binary = binary
        self.config = config
        self.pacer = RequestPacer(config.request_interval_s)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        config = "\n".join(
            "header = " + dumps(f"{name}: {request.headers[name]}")
            for name in CURL_HEADERS
            if name in request.headers
        )
        with NamedTemporaryFile() as body:
            body.write(request.read())
            body.flush()
            command = [
                self.binary,
                "--disable",
                "--silent",
                "--noproxy",
                "*",
                "--ipv4",
                "--http1.1",
                "--connect-timeout",
                str(self.config.connect_timeout_s or self.config.timeout_s),
                "--max-time",
                str(self.config.timeout_s),
                "--config",
                "-",
                "--request",
                request.method,
                "--data-binary",
                f"@{body.name}",
                "--write-out",
                CURL_TRANSFER_FORMAT,
                str(request.url),
            ]
            for retry in range(self.config.connect_retries + 1):
                self.pacer.wait()
                result = run(command, input=config.encode(), capture_output=True, check=False)
                content, _, statistics = result.stdout.rpartition(b"\n")
                transfer = statistics.split()
                if retry == self.config.connect_retries or not _connection_failed_before_request(
                    result.returncode, transfer
                ):
                    break

        if result.returncode == CURL_TIMEOUT_EXIT:
            raise httpx.TimeoutException("curl request timed out", request=request)
        if result.returncode:
            raise httpx.ConnectError(f"curl exit code {result.returncode}", request=request)
        code = transfer[0] if transfer else b""
        if not code.isdigit() or not 100 <= int(code) <= 599:
            raise httpx.RemoteProtocolError("curl did not return an HTTP status", request=request)
        return httpx.Response(int(code), content=content, request=request)
