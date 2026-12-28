"""Opt-in host admission wiring. No engine, service or device runtime is imported."""

from functools import partial

from ....harness.executor.stream_pool import observer
from ....harness.manager.stream_pool import admission


def prepare(pool, work, session, identity, relative, before, after, *, fixture_roots):
    return admission.prepare(pool, work, session, identity, relative, before, after,
                             fixture_roots=fixture_roots)


def verify_isolation(environment, session, timeout):
    return observer.controls(environment, session, timeout)


def replay(environment, session, source, probe, model, timeout, cases, expected, settings,
           *, coverage_deadline=None):
    return observer.observe(
        environment, session, source, probe, model, timeout,
        partial(admission.check, cases=cases, expected=expected,
                coverage_deadline=coverage_deadline), expected["files"], settings,
    )
