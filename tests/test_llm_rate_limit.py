import time

from crossloop.llm.base import LLMMessage, LLMProvider, LLMResponse


class ThrottledFakeProvider(LLMProvider):
    async def complete(self, messages, *, json_mode=False):
        await self._throttle()
        return LLMResponse(text="ok", model=self.model_name)


async def test_throttle_sleeps_when_called_too_soon(monkeypatch):
    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr("crossloop.llm.base.asyncio.sleep", fake_sleep)

    provider = ThrottledFakeProvider(model_name="m", api_key="k", min_request_interval_seconds=1.0)
    provider._last_request_monotonic = time.monotonic()  # simulate a call that "just happened"
    await provider.complete([LLMMessage(role="user", content="hi")])

    assert len(sleeps) == 1
    assert 0.9 < sleeps[0] <= 1.0


async def test_throttle_skips_sleep_once_interval_has_elapsed(monkeypatch):
    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr("crossloop.llm.base.asyncio.sleep", fake_sleep)

    provider = ThrottledFakeProvider(
        model_name="m", api_key="k", min_request_interval_seconds=0.0001
    )
    provider._last_request_monotonic = time.monotonic() - 10  # long ago
    await provider.complete([LLMMessage(role="user", content="hi")])

    assert sleeps == []


async def test_throttle_noop_when_interval_is_zero(monkeypatch):
    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr("crossloop.llm.base.asyncio.sleep", fake_sleep)

    provider = ThrottledFakeProvider(model_name="m", api_key="k", min_request_interval_seconds=0.0)
    await provider.complete([LLMMessage(role="user", content="hi")])
    await provider.complete([LLMMessage(role="user", content="hi")])

    assert sleeps == []
