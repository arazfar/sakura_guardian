"""The answer, written by a model: the question and its passages in, one grounded reply out.

The model is the ai& API, reached through an OpenAI-compatible client, and it
stays off until the operator sets the key: ``AIAND_API_KEY`` — an environment
variable, or the same key in a ``.env`` file in the folder the server is run
from (a real variable always wins over the file). The endpoint and the model
have defaults — the ai& API's address and its DeepSeek Flash — so the key is
the only required setting. Without it there is no synthesizer, ``GET /me`` says
so, and the page keeps showing passages as it does without this module.

The model only ever receives the question and the passages retrieved for the
asking client — five of them, from that client's own knowledge base. What it
writes back must be one JSON object: the answer, its cautions, and the numbers
of the passages it used. Nothing else reaches the
caller: a number that points at no passage is dropped, and the citations shown
are always the stored passages themselves, never anything the model wrote.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI, OpenAIError

from kb.models import Passage

API_KEY_ENV = "AIAND_API_KEY"
BASE_URL_ENV = "AIAND_BASE_URL"
MODEL_ENV = "AIAND_MODEL"
REASONING_ENV = "AIAND_REASONING"
TIMEOUT_ENV = "AIAND_TIMEOUT"
DOTENV_FILE = ".env"
DEFAULT_BASE_URL = "https://api.aiand.com/v1"  # OpenAI-compatible: /chat/completions and /models
DEFAULT_MODEL = "deepseek-ai/deepseek-v4.1-flash-1017"  # DeepSeek Flash
# The model's own reasoning default is "high": it thinks for tens of seconds before
# answering. An answer grounded in five short passages does not need that, so the
# effort is asked down to "none"; set AIAND_REASONING to "low", "high", … to ask
# harder, or to "off" to send no reasoning setting at all.
DEFAULT_REASONING = "none"
DEFAULT_TIMEOUT = 60.0

SOURCE_NAMES = {"email": "メール", "minutes": "議事録", "chat": "チャット", "document": "文書"}

SYSTEM_PROMPT = """あなたは社内資料のアシスタントです。質問には、示された資料の抜粋だけを根拠に答えます。

- 抜粋にないことを書いてはいけません。答えが抜粋にない場合は、answerにその旨（例: 「資料にその情報はありません」）とだけ書き、cautions・citesを空にします。
- answerは質問と同じ言語で書きます。
- cautionsには、注意点やまだ確認できていないことを書きます。
- citesには、回答の根拠にした抜粋の番号（1から始まる）を書きます。

それ以外のテキストは書かず、次の形のJSONだけを返してください:
{"answer": 文字列, "cautions": [文字列], "cites": [番号]}"""


class SynthesisError(RuntimeError):
    """Raised when the model could not be asked, or did not return the agreed JSON."""


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    api_key: str
    model: str
    reasoning: str = DEFAULT_REASONING
    timeout: float = DEFAULT_TIMEOUT


def _dotenv(path: Path) -> dict[str, str]:
    """The ``KEY=VALUE`` lines of a ``.env`` file, quotes stripped; missing file, none.

    Keys are kept without case (upper-case), so ``aiand_api_key`` in the file
    is read like ``AIAND_API_KEY``.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    values: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values.setdefault(key.strip().upper(), value.strip().strip("'\""))
    return values


def llm_config() -> LLMConfig | None:
    """The ai& settings, or None while the feature is off.

    Only the key is required; the endpoint, the model and the reasoning effort
    fall back to the ai& API's address, its DeepSeek Flash, and a quick answer.
    Re-read on every call, so the operator can turn the feature on or off by
    editing the environment or the ``.env`` file, without restarting the server.
    """
    file_values = _dotenv(Path.cwd() / DOTENV_FILE)

    def pick(name: str) -> str:
        return (os.environ.get(name) or file_values.get(name) or "").strip()

    api_key = pick(API_KEY_ENV)
    if not api_key:
        return None
    try:
        timeout = float(pick(TIMEOUT_ENV) or DEFAULT_TIMEOUT)
    except ValueError:
        timeout = DEFAULT_TIMEOUT
    return LLMConfig(
        base_url=pick(BASE_URL_ENV) or DEFAULT_BASE_URL,
        api_key=api_key,
        model=pick(MODEL_ENV) or DEFAULT_MODEL,
        reasoning=pick(REASONING_ENV) or DEFAULT_REASONING,
        timeout=timeout,
    )


@dataclass(frozen=True)
class Synthesis:
    """What the model wrote back, and which passages (1-based) the answer rests on."""

    answer: str
    cautions: list[str]
    cites: list[int]


_UNESCAPE = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f"}


class _AnswerStream:
    """Pulls the answer's text out of the JSON object while the model is still writing it.

    The agreed reply puts ``answer`` first, so its value can be shown as it
    grows. Chunks may split anywhere — inside the key, inside an escape, inside
    a ``\\uXXXX`` — so every boundary is fed one character at a time once the
    value's opening quote is found.
    """

    KEY = '"answer"'

    def __init__(self) -> None:
        self._pending = ""  # raw text arrived but not yet classified
        self._state = "key"  # key -> opening quote -> inside the value's text -> closed
        self._escape = ""  # "", or "\\" for one pending character, or "u" plus up to four hex digits
        self.answer = ""  # the value's text so far, un-escaped

    def feed(self, chunk: str) -> bool:
        """Take one more piece of the model's raw text; say whether the answer grew."""
        self._pending += chunk
        grew = False
        while self._pending:
            if self._state == "key":
                start = self._pending.find(self.KEY)
                if start == -1:
                    # The key may be split across chunks: keep enough to complete it.
                    self._pending = self._pending[-(len(self.KEY) - 1) :]
                    break
                self._pending = self._pending[start + len(self.KEY) :]
                self._state = "opening"
            elif self._state == "opening":
                char, self._pending = self._pending[0], self._pending[1:]
                if char == '"':
                    self._state = "text"
            elif self._state == "text":
                if not self._escape:
                    char, self._pending = self._pending[0], self._pending[1:]
                    if char == "\\":
                        self._escape = "\\"
                    elif char == '"':
                        self._state = "closed"
                    else:
                        self.answer += char
                        grew = True
                elif self._escape == "\\":
                    char, self._pending = self._pending[0], self._pending[1:]
                    if char == "u":
                        self._escape = "u"
                    else:
                        self.answer += _UNESCAPE.get(char, char)
                        self._escape = ""
                        grew = True
                else:  # collecting \uXXXX
                    wanted = 5 - len(self._escape)
                    take, self._pending = self._pending[:wanted], self._pending[wanted:]
                    self._escape += take
                    if len(self._escape) == 5:
                        try:
                            self.answer += chr(int(self._escape[1:], 16))
                            grew = True
                        except ValueError:
                            pass  # not a real escape: drop it rather than break the stream
                        self._escape = ""
            else:  # closed: the answer is complete; the rest of the object is not streamed
                self._pending = ""
        return grew


def _user_prompt(question: str, passages: Sequence[Passage]) -> str:
    lines = [f"質問: {question}", "", "資料の抜粋:"]
    for number, passage in enumerate(passages, 1):
        kind = SOURCE_NAMES.get(passage.source, passage.source)
        lines += [f"[{number}] {passage.title}（{kind}、{passage.date}）", passage.text, ""]
    return "\n".join(lines).strip()


def _json_object(text: str) -> dict:
    """The JSON object in a reply, even if the model fenced it or wrote prose around it."""
    stripped = text.strip()
    candidates = [stripped]
    start, end = stripped.find("{"), stripped.rfind("}")
    if start != -1 and end > start:
        candidates.append(stripped[start : end + 1])
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    raise SynthesisError(f"the reply was not the agreed JSON: {stripped[:120]!r}")


def _strings(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _cites(value: object, passage_count: int) -> list[int]:
    """Passage numbers as given, kept once each and in order, only those that point at a passage."""
    numbers: list[int] = []
    for item in value if isinstance(value, list) else []:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            number = item
        elif isinstance(item, float) and item.is_integer():
            number = int(item)
        elif isinstance(item, str) and item.strip().isdigit():
            number = int(item)
        else:
            continue
        if 1 <= number <= passage_count and number not in numbers:
            numbers.append(number)
    return numbers


def _parse(text: str, passage_count: int) -> Synthesis:
    data = _json_object(text)
    answer = data.get("answer")
    if not isinstance(answer, str):
        raise SynthesisError(f"the reply has no answer string: {str(data)[:120]!r}")
    return Synthesis(
        answer=answer,
        cautions=_strings(data.get("cautions")),
        cites=_cites(data.get("cites"), passage_count),
    )


class Synthesizer:
    """One configured model. Only the question and its passages ever reach it."""

    def __init__(self, config: LLMConfig) -> None:
        self._model = config.model
        self._reasoning = config.reasoning
        # No retries: an unhappy API fails fast, and the page falls back to passages.
        self._client = OpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            timeout=config.timeout,
            max_retries=0,
        )

    def _payload(self, question: str, passages: Sequence[Passage]) -> dict:
        # Only model and messages are sent, plus the reasoning effort: JSON mode
        # and temperature are not agreed with the ai& API yet, so nothing depends on them.
        ask = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _user_prompt(question, passages)},
            ],
        }
        if self._reasoning != "off":
            ask["reasoning_effort"] = self._reasoning
        return ask

    def synthesize(self, question: str, passages: Sequence[Passage]) -> Synthesis:
        try:
            reply = self._client.chat.completions.create(**self._payload(question, passages))
        except OpenAIError as exc:
            raise SynthesisError(f"the ai& API did not answer: {exc}") from exc
        content = reply.choices[0].message.content if reply.choices else None
        if not isinstance(content, str) or not content.strip():
            raise SynthesisError("the ai& API returned no message text")
        return _parse(content, len(passages))

    def synthesize_stream(self, question: str, passages: Sequence[Passage]):
        """Yield ``("text", <answer so far>)`` as the model writes, then ``("result", Synthesis)``.

        May raise ``SynthesisError`` after text was already yielded: the caller's
        stream is open by then, so the caller decides what to tell the reader.
        """
        extractor = _AnswerStream()
        raw = ""
        try:
            stream = self._client.chat.completions.create(
                **self._payload(question, passages), stream=True
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if not delta:
                    continue
                raw += delta
                if extractor.feed(delta):
                    yield ("text", extractor.answer)
        except OpenAIError as exc:
            raise SynthesisError(f"the ai& API did not answer: {exc}") from exc
        yield ("result", _parse(raw, len(passages)))


_cached: tuple[LLMConfig, Synthesizer] | None = None


def get_synthesizer() -> Synthesizer | None:
    """The configured synthesizer, built once per configuration; None while the feature is off."""
    global _cached
    config = llm_config()
    if config is None:
        return None
    if _cached is None or _cached[0] != config:
        _cached = (config, Synthesizer(config))
    return _cached[1]
