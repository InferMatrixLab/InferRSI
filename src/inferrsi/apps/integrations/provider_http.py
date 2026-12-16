"""HTTP endpoint and credential rules shared by model providers."""

import ipaddress
import urllib.parse
import urllib.request


def _is_loopback_host(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects so provider credentials and prompts stay on the configured origin."""

    def _reject(self, fp, code: int) -> None:
        if fp is not None:
            fp.close()
        raise ValueError(
            f"Provider HTTP redirects are not permitted (status {code}); "
            "credentials and evidence stay bound to the configured origin"
        )

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self._reject(fp, code)

    def http_error_302(self, req, fp, code, msg, headers):
        self._reject(fp, code)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def open_provider_request(
    request: urllib.request.Request, *, timeout: float, direct_only: bool = False,
):
    handlers: list[urllib.request.BaseHandler] = [_NoRedirectHandler()]
    if direct_only:
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    return opener.open(request, timeout=timeout)


def chat_endpoint(base_url: str, api_key_env: str | None) -> tuple[str, str | None]:
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url must be a nonempty https:// or loopback http:// URL")
    parsed = urllib.parse.urlsplit(base_url.strip())
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise ValueError("base_url must be a valid https:// or loopback http:// URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("base_url must not embed credentials in userinfo")
    if parsed.query or parsed.fragment:
        raise ValueError("base_url must not contain query parameters or fragments")
    # Accessing parsed.port validates the port syntax at construction time.
    _ = parsed.port
    if parsed.scheme == "http":
        if not _is_loopback_host(parsed.hostname):
            raise ValueError(
                "Remote provider base_url must use https://; plaintext http:// is only "
                "permitted for unauthenticated loopback endpoints (localhost, 127.0.0.1, ::1)"
            )
        if api_key_env is not None:
            raise ValueError(
                "Plaintext loopback http:// endpoints cannot send Bearer credentials; "
                "omit --api-key-env / api_key_env for an unauthenticated local endpoint "
                "or use https://"
            )
        env_var: str | None = None
    else:
        resolved_env = "OPENAI_API_KEY" if api_key_env is None else api_key_env
        if not isinstance(resolved_env, str) or not resolved_env.strip():
            raise ValueError("api_key_env must be a nonempty environment variable name")
        env_var = resolved_env.strip()
    return base_url.strip().rstrip("/") + "/chat/completions", env_var
