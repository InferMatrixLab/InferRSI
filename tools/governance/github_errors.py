"""Bounded GitHub diagnostics shared by trusted policy and PR reporting."""

import json
import re
import time


def json_type(value):
    """Fixed JSON shape vocabulary; never use a server-provided type or key name."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    if isinstance(value, str):
        return "string"
    return "number"


class GitHubHTTPError(OSError):
    """An allowlisted diagnostic, never a raw response body or credential-bearing URL."""

    def __init__(self, error):
        self.code = error.code
        headers = error.headers or {}
        self.delay = None
        retry_after = headers.get("Retry-After", "")
        remaining = headers.get("X-RateLimit-Remaining", "")
        reset = headers.get("X-RateLimit-Reset", "")
        if re.fullmatch(r"[0-9]{1,10}", retry_after):
            self.delay = max(1, int(retry_after))
        elif remaining == "0" and re.fullmatch(r"[0-9]{1,10}", reset):
            self.delay = max(1, int(reset) - int(time.time()) + 1)
        body = None
        body_parse = "read-error"
        read_limit_reached = None
        try:
            raw = error.read(8192)
            read_limit_reached = len(raw) >= 8192
            body_parse = "invalid-json"
            body = json.loads(raw)
            body_parse = "ok"
        except (ValueError, OSError, TypeError, AttributeError):
            pass
        error.close()
        message = body.get("message", "") if isinstance(body, dict) else ""
        message = message.lower() if isinstance(message, str) else ""
        rate = self.code == 429 or (self.code == 403 and (
            remaining == "0" or self.delay is not None or "rate limit" in message))
        if rate:
            category = "rate-limit"
        elif self.code == 401 or (self.code == 403 and any(text in message for text in (
                "resource not accessible", "insufficient permission", "requires authentication"))):
            category = "permission"
        elif self.code == 422:
            category = "validation"
        else:
            category = "unknown"
        self.category = category
        self.reason = "unknown"
        detail = {"http_status": self.code, "category": category}
        if self.code == 422:
            # Recognize only the explicit status-capacity response, never infer it from
            # HTTP 422, an arbitrary validation message, or the locally counted history.
            capacity_message = "this sha and context has reached the maximum number of statuses."
            errors = body.get("errors", []) if isinstance(body, dict) else []
            # GitHub may return the same capacity diagnostic directly as `errors`
            # rather than in a Status/custom array. Match only this fixed full text.
            # The verified service response can include this exact validation prefix.
            # Do not accept arbitrary prefixes/suffixes or substring matches.
            capacity_strings = {capacity_message, "validation failed: " + capacity_message}
            capacity = (isinstance(errors, str) and
                        errors.strip().lower() in capacity_strings) or (
                isinstance(errors, list) and any(
                    isinstance(item, dict) and item.get("resource") == "Status"
                    and item.get("code") == "custom"
                    and isinstance(item.get("message"), str)
                    and item["message"].strip().lower() == capacity_message
                    for item in errors))
            self.reason = "status-capacity" if capacity else "unknown"
            detail["reason"] = self.reason
            # Structural telemetry only: fixed types/booleans and counts bounded to
            # the first 20 entries. No response keys, values or message fragments.
            present = isinstance(body, dict) and "errors" in body
            sample = errors[:20] if isinstance(errors, list) else []
            detail["response_shape"] = {
                "body_parse": body_parse,
                "body_type": json_type(body) if body_parse == "ok" else "unavailable",
                # Reaching the read bound does not prove the response was truncated.
                "read_limit_reached": read_limit_reached,
                "errors_present": present,
                "errors_type": json_type(errors) if present else "absent",
                "errors_sample_count": len(sample),
                "errors_sample_truncated": isinstance(errors, list) and len(errors) > 20,
                "object_entries": sum(isinstance(item, dict) for item in sample),
                "string_entries": sum(isinstance(item, str) for item in sample),
                "other_entries": sum(not isinstance(item, (dict, str)) for item in sample),
            }
            # Retain only fixed vocabulary, never values or free-form server messages.
            validation = []
            if isinstance(errors, list):
                for item in errors[:20]:
                    if not isinstance(item, dict):
                        continue
                    safe = {key: item[key] for key, allowed in {
                        "resource": {"Status"},
                        "field": {"state", "context", "description", "target_url", "sha"},
                        "code": {"missing", "missing_field", "invalid", "already_exists",
                                 "unprocessable", "custom"},
                    }.items() if isinstance(item.get(key), str) and item[key] in allowed}
                    if safe and safe not in validation:
                        validation.append(safe)
            detail["response_shape"]["allowlisted_detail_count"] = len(validation)
            if validation:
                detail["validation"] = validation
        # Only numeric rate metadata and a bounded request ID are safe to retain. Response
        # messages/errors may echo user content, tokens or URLs, so they are never logged.
        for name in ("X-RateLimit-Remaining", "X-RateLimit-Reset", "Retry-After"):
            value = headers.get(name, "")
            if re.fullmatch(r"[0-9]{1,10}", value):
                detail[name.lower()] = int(value)
        request_id = headers.get("X-GitHub-Request-Id", "")
        if re.fullmatch(r"[A-Fa-f0-9:]{1,80}", request_id):
            detail["request_id"] = request_id
        super().__init__("GitHub API " + json.dumps(detail, sort_keys=True))
