"""Assemble the sealed Indexer tool and its separate Manager settlement operation."""

from inferrsi.harness.manager import _delegated_find
from inferrsi.knowledge.atomic.delivery import assemble_context_text
from inferrsi.knowledge.atomic.library import InstalledKnowledge
from inferrsi.knowledge.atomic.ranking_policy import managed_ranking_policy


def issue_ticket(session, options):
    return _delegated_find.issue(session, options, InstalledKnowledge.installed())


def ticket_command(args):
    if args.operation == "cancel":
        return _delegated_find.settle(args.session, args.ticket, cancel=True)
    sealed = InstalledKnowledge.installed()
    if args.operation == "prepare":
        return _delegated_find.prepare(
            args.session, args.ticket, sealed=sealed, ranking_policy_for=managed_ranking_policy,
            assemble_context=assemble_context_text,
        )
    return _delegated_find.settle(args.session, args.ticket, sealed=sealed)
