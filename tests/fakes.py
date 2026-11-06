"""A fake model for tests: stands in for OpenRouter, so tests need no network and cost nothing."""

import json
from types import SimpleNamespace


class FakeModel:
    """Replays scripted replies in order and records every request it gets."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(choices=[SimpleNamespace(message=reply)])


def tool_call(name, args, call_id="call_1"):
    """A model reply that asks for one tool."""
    call = SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(args)))
    return SimpleNamespace(content=None, tool_calls=[call])


def text(content):
    """A model reply in plain text."""
    return SimpleNamespace(content=content, tool_calls=None)
