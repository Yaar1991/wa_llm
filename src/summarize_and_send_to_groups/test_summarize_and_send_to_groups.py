import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

import summarize_and_send_to_groups as summary_module
from config import Settings
from models import Group, Message, Sender
from summarize_and_send_to_groups import (
    CONTEXT_START,
    CURRENT_START,
    _generate,
    clean_output,
    introduced_scripts,
    pack_chunks,
    pack_chunks_with_context,
    resolve_hebrew_names,
    summarize,
    summarize_and_send_to_group,
    summarize_and_send_to_groups,
)
from whatsapp.jid import parse_jid

GROUP_JID = "123456789-123456@g.us"


def _settings(**overrides) -> Settings:
    # No Hebrew names file by default, so tests don't write to the repo.
    overrides.setdefault("hebrew_names_file", "")
    overrides.setdefault("participant_notes_file", "")
    overrides.setdefault("learned_notes_file", "")
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        db_uri="postgresql+asyncpg://u:p@localhost/db",
        whatsapp_host="http://localhost:3000",
        **overrides,
    )


def _messages(count: int, text: str = "הודעה") -> list[Message]:
    start = datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)
    messages = []
    for i in range(count):
        m = Message(
            message_id=f"m{i}",
            chat_jid=GROUP_JID,
            sender_jid="111@s.whatsapp.net",
            text=f"{text} {i}",
            timestamp=start + timedelta(minutes=i),
        )
        m.sender = Sender(jid="111@s.whatsapp.net", push_name="Dana")
        messages.append(m)
    return messages


class RecordingModel:
    """FunctionModel that records (system prompt, user prompt) for each call."""

    def __init__(self, reply: str = "סיכום"):
        self.calls: list[tuple[str, str]] = []
        self.reply = reply
        self.model = FunctionModel(self._respond)

    def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        request = messages[-1]
        assert isinstance(request, ModelRequest)
        system = "".join(
            p.content for p in request.parts if isinstance(p, SystemPromptPart)
        )
        user = "".join(
            str(p.content) for p in request.parts if isinstance(p, UserPromptPart)
        )
        self.calls.append((system, user))
        return ModelResponse(parts=[TextPart(f"{self.reply} {len(self.calls)}")])


def test_pack_chunks_respects_limit_and_order():
    chunks = pack_chunks(["aaaa", "bbbb", "cccc"], max_chars=9)
    assert chunks == ["aaaa\nbbbb", "cccc"]


def test_pack_chunks_truncates_oversized_item():
    assert pack_chunks(["x" * 20, "y"], max_chars=10) == ["x" * 10, "y"]


def test_clean_output_removes_think_blocks_and_mentions():
    text = "<think>reasoning here</think>\nסיכום: @972501234567 אמר שלום"
    assert clean_output(text) == "סיכום: 972501234567 אמר שלום"


async def test_summarize_single_chunk_uses_quick_summary_prompt():
    recorder = RecordingModel()

    result = await summarize(recorder.model, _settings(), "משפחה", _messages(3))

    assert result == "סיכום 1"
    assert len(recorder.calls) == 1
    system, user = recorder.calls[0]
    assert "Hebrew" in system and '"משפחה"' in system
    assert "Dana: הודעה 0" in user


async def test_summarize_long_chat_in_parts_then_merges():
    recorder = RecordingModel()
    settings = _settings(summary_chunk_max_chars=1000)
    messages = _messages(60, text="x" * 40)  # ~60 lines of ~60 chars

    result = await summarize(recorder.model, settings, "group", messages)

    partial_calls = [c for c in recorder.calls if "part " in c[0]]
    assert len(partial_calls) >= 2
    assert all(len(user) <= 1000 for _, user in partial_calls)
    final_system, final_user = recorder.calls[-1]
    assert "notes about consecutive parts" in final_system
    assert "---" in final_user
    assert result == f"סיכום {len(recorder.calls)}"


def _session_returning(messages: list[Message]) -> MagicMock:
    session = MagicMock()
    result = MagicMock()
    result.all.return_value = messages
    session.exec = AsyncMock(return_value=result)
    session.commit = AsyncMock()
    return session


@pytest.fixture
def send_mock(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock()
    monkeypatch.setattr(summary_module.BaseHandler, "send_message", mock)
    return mock


async def test_summarize_and_send_to_group_sends_and_advances_clock(send_mock):
    last_sync = datetime(2026, 1, 1, 9, 0)
    group = Group(group_jid=GROUP_JID, group_name="g", managed=True)
    group.last_summary_sync = last_sync
    session = _session_returning(_messages(20))

    status = await summarize_and_send_to_group(
        _settings(), session, AsyncMock(), group, RecordingModel().model, 15
    )

    assert status == "sent"
    # The brief recap (second model call) goes out first, then the full summary.
    assert send_mock.await_args_list == [
        call(GROUP_JID, "*בקצרה:*\nסיכום 2"),
        call(GROUP_JID, "סיכום 1"),
    ]
    assert group.last_summary_sync > last_sync
    session.commit.assert_awaited_once()

    # The query excludes messages the bot sent.
    query = str(session.exec.await_args.args[0])
    assert "message.sent_by_bot IS false" in query


async def test_summarize_and_send_to_group_skips_small_backlog(send_mock):
    last_sync = datetime(2026, 1, 1, 9, 0)
    group = Group(group_jid=GROUP_JID, group_name="g", managed=True)
    group.last_summary_sync = last_sync
    recorder = RecordingModel()

    status = await summarize_and_send_to_group(
        _settings(),
        _session_returning(_messages(3)),
        AsyncMock(),
        group,
        recorder.model,
        15,
    )

    assert status == "skipped"
    assert recorder.calls == []
    send_mock.assert_not_awaited()
    assert group.last_summary_sync == last_sync


async def test_summarize_and_send_to_group_keeps_clock_when_send_fails(send_mock):
    send_mock.side_effect = RuntimeError("whatsapp down")
    last_sync = datetime(2026, 1, 1, 9, 0)
    group = Group(group_jid=GROUP_JID, group_name="g", managed=True)
    group.last_summary_sync = last_sync

    status = await summarize_and_send_to_group(
        _settings(),
        _session_returning(_messages(20)),
        AsyncMock(),
        group,
        RecordingModel().model,
        15,
    )

    assert status == "failed"
    assert group.last_summary_sync == last_sync


async def test_summarize_and_send_to_groups_unloads_model_after_use(
    monkeypatch: pytest.MonkeyPatch, send_mock
):
    group = Group(group_jid=GROUP_JID, group_name="g", managed=True)
    group.last_summary_sync = datetime(2026, 1, 1, 9, 0)

    groups_result = MagicMock()
    groups_result.all.return_value = [group]
    messages_result = MagicMock()
    messages_result.all.return_value = _messages(20)
    session = MagicMock()
    session.exec = AsyncMock(side_effect=[groups_result, messages_result])
    session.commit = AsyncMock()

    unload = AsyncMock()
    monkeypatch.setattr(summary_module, "unload_model", unload)
    monkeypatch.setattr(
        summary_module, "build_model", lambda settings: RecordingModel().model
    )

    whatsapp = AsyncMock()
    results = await summarize_and_send_to_groups(_settings(), session, whatsapp)

    assert results == {"g": "sent"}
    unload.assert_awaited_once()
    # A successful run sends no alert.
    whatsapp.send_message.assert_not_awaited()


def _owner_whatsapp() -> AsyncMock:
    whatsapp = AsyncMock()
    # A linked device JID, as gowa reports it: alerts go to the plain number.
    whatsapp.get_my_jid.return_value = parse_jid("972500000000.0:12@s.whatsapp.net")
    whatsapp.get_my_name.return_value = None
    return whatsapp


def _session_with_group(*results: object) -> MagicMock:
    group = Group(group_jid=GROUP_JID, group_name="g", managed=True)
    group.last_summary_sync = datetime(2026, 1, 1, 9, 0)
    groups_result = MagicMock()
    groups_result.all.return_value = [group]
    session = MagicMock()
    session.exec = AsyncMock(side_effect=[groups_result, *results])
    session.commit = AsyncMock()
    return session


async def test_failed_group_alerts_the_owner_in_their_own_chat(
    monkeypatch: pytest.MonkeyPatch, send_mock
):
    messages_result = MagicMock()
    messages_result.all.return_value = _messages(20)
    session = _session_with_group(messages_result)
    monkeypatch.setattr(summary_module, "unload_model", AsyncMock())
    monkeypatch.setattr(
        summary_module, "summarize_with_brief", AsyncMock(side_effect=OSError("down"))
    )
    whatsapp = _owner_whatsapp()

    results = await summarize_and_send_to_groups(
        _settings(), session, whatsapp, model=RecordingModel().model
    )

    assert results == {"g": "failed"}
    send_mock.assert_not_awaited()  # nothing posted to the group
    whatsapp.send_message.assert_awaited_once()
    request = whatsapp.send_message.await_args.args[0]
    assert request.phone == "972500000000@s.whatsapp.net"
    assert "g" in request.message and "Ollama" in request.message


async def test_crashed_run_alerts_the_owner_and_still_raises(send_mock):
    session = _session_with_group(RuntimeError("db gone"))
    whatsapp = _owner_whatsapp()

    with pytest.raises(RuntimeError, match="db gone"):
        await summarize_and_send_to_groups(
            _settings(), session, whatsapp, model=RecordingModel().model
        )

    whatsapp.send_message.assert_awaited_once()
    assert "RuntimeError" in whatsapp.send_message.await_args.args[0].message


async def test_alert_that_cannot_be_sent_does_not_break_the_run(
    monkeypatch: pytest.MonkeyPatch, send_mock
):
    messages_result = MagicMock()
    messages_result.all.return_value = _messages(20)
    session = _session_with_group(messages_result)
    monkeypatch.setattr(
        summary_module, "summarize_with_brief", AsyncMock(side_effect=OSError("down"))
    )
    whatsapp = _owner_whatsapp()
    whatsapp.send_message.side_effect = RuntimeError("whatsapp down")

    results = await summarize_and_send_to_groups(
        _settings(), session, whatsapp, model=RecordingModel().model
    )

    assert results == {"g": "failed"}


def test_introduced_scripts_only_flags_alphabets_missing_from_chat():
    assert introduced_scripts("הנה סיכום מהحدث最近", "שלום לכולם") == {
        "arabic",
        "cjk",
    }
    # Arabic quoted in the chat itself is allowed in the summary.
    assert introduced_scripts("הוא אמר سلام", "דנה: سلام לכולם") == set()


async def test_generate_retries_when_model_drifts_into_another_alphabet():
    replies = iter(["סיכום מה最近 קרה", "סיכום מה שקרה"])

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(next(replies))])

    result = await _generate(
        FunctionModel(respond),
        _settings(),
        "quick_summary.j2",
        "דנה: שלום",
        group_name="g",
    )

    assert result == "סיכום מה שקרה"


async def test_generate_strips_foreign_alphabet_as_last_resort():
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart("סיכום 最近 של היום")])

    result = await _generate(
        FunctionModel(respond),
        _settings(),
        "quick_summary.j2",
        "דנה: שלום",
        group_name="g",
    )

    assert result == "סיכום של היום"


async def test_summarize_uses_own_name_for_unnamed_owner():
    recorder = RecordingModel()
    message = Message(
        message_id="m1",
        chat_jid=GROUP_JID,
        sender_jid="972500000000@s.whatsapp.net",
        text="I typed this",
        timestamp=datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc),
    )

    await summarize(
        recorder.model,
        _settings(),
        "g",
        [message],
        fallback_names={"972500000000": "Yaar"},
    )

    assert "Yaar: I typed this" in recorder.calls[0][1]


async def test_summarize_and_send_to_group_sends_full_summary_when_brief_fails(
    monkeypatch: pytest.MonkeyPatch, send_mock
):
    monkeypatch.setattr(
        summary_module, "summarize_brief", AsyncMock(side_effect=RuntimeError("llm"))
    )
    group = Group(group_jid=GROUP_JID, group_name="g", managed=True)
    group.last_summary_sync = datetime(2026, 1, 1, 9, 0)

    status = await summarize_and_send_to_group(
        _settings(),
        _session_returning(_messages(20)),
        AsyncMock(),
        group,
        RecordingModel().model,
        15,
    )

    assert status == "sent"
    send_mock.assert_awaited_once_with(GROUP_JID, "סיכום 1")


async def test_brief_recap_is_written_from_the_full_summary():
    recorder = RecordingModel()

    await summary_module.summarize_brief(
        recorder.model, _settings(), "משפחה", "• דנה שאלה על הטיול"
    )

    system, user = recorder.calls[0]
    assert "one very brief paragraph" in system and '"משפחה"' in system
    assert user == "• דנה שאלה על הטיול"


async def test_new_names_get_a_hebrew_spelling_saved_to_the_file(tmp_path: Path):
    names_file = tmp_path / "names" / "hebrew_names.json"
    settings = _settings(hebrew_names_file=str(names_file))
    recorder = RecordingModel(reply="1. דנה\n")

    result = await summarize(recorder.model, settings, "g", _messages(2))

    assert json.loads(names_file.read_text(encoding="utf-8")) == {"Dana": "דנה"}
    names_system, names_user = recorder.calls[0]
    assert "Hebrew letters" in names_system and names_user == "1. Dana"
    # The transcript the summary is written from already uses the Hebrew name.
    assert "דנה: הודעה 0" in recorder.calls[1][1]
    assert "Dana" not in recorder.calls[1][1]
    assert result


async def test_known_and_hebrew_names_need_no_model_call(tmp_path: Path):
    names_file = tmp_path / "hebrew_names.json"
    names_file.write_text(json.dumps({"Dana": "דנה"}), encoding="utf-8")
    settings = _settings(hebrew_names_file=str(names_file))
    recorder = RecordingModel()
    hebrew = _messages(1)[0]
    hebrew.sender = Sender(jid="222@s.whatsapp.net", push_name="יוסי")

    names = await resolve_hebrew_names(
        recorder.model, settings, [*_messages(2), hebrew]
    )

    assert names == {"Dana": "דנה"}
    assert recorder.calls == []


async def test_unusable_spelling_is_not_saved(tmp_path: Path):
    names_file = tmp_path / "hebrew_names.json"
    settings = _settings(hebrew_names_file=str(names_file))
    recorder = RecordingModel(reply="1. Dana")

    names = await resolve_hebrew_names(recorder.model, settings, _messages(1))

    assert names == {}
    assert not names_file.exists()


async def test_brief_recap_is_written_from_the_transcript_of_a_short_chat():
    recorder = RecordingModel()

    summaries = await summary_module.summarize_with_brief(
        recorder.model, _settings(), "g", _messages(3)
    )

    assert (summaries.full, summaries.brief) == ("סיכום 1", "סיכום 2")
    assert summaries.source_kind == "transcript"
    brief_system, brief_user = recorder.calls[1]
    assert "how much weight each discussion had" in brief_system
    assert "Dana: הודעה 0" in brief_user


async def test_brief_recap_of_a_long_chat_is_written_from_the_part_notes():
    recorder = RecordingModel()
    settings = _settings(summary_chunk_max_chars=1000)

    summaries = await summary_module.summarize_with_brief(
        recorder.model, settings, "g", _messages(60, text="x" * 40)
    )

    assert summaries.source_kind == "notes"
    brief_system, brief_user = recorder.calls[-1]
    assert "notes, written in Hebrew" in brief_system
    assert "---" in brief_user


async def test_prompts_cover_sarcasm_empty_shares_and_participant_notes(
    tmp_path: Path,
):
    notes_file = tmp_path / "participants.txt"
    notes_file.write_text(
        "# a comment\nDana: sarcastic, mocks the coalition\nYossi:\n", encoding="utf-8"
    )
    learned_file = tmp_path / "learned.txt"
    learned_file.write_text("Dana: learned note\nMike: short messages\n", "utf-8")
    settings = _settings(
        participant_notes_file=str(notes_file), learned_notes_file=str(learned_file)
    )
    recorder = RecordingModel()

    await summarize(recorder.model, settings, "g", _messages(3))

    system = recorder.calls[0][0]
    assert "sarcastic message as the writer's real opinion" in system
    assert "only says that something was shared" in system
    # The owner's note wins over the learned one; empty notes are dropped.
    assert "Dana: sarcastic, mocks the coalition" in system
    assert "Mike: short messages" in system
    assert "learned note" not in system and "Yossi" not in system


async def test_sent_summary_updates_learned_notes(tmp_path: Path, send_mock):
    learned_file = tmp_path / "learned.txt"
    learned_file.write_text("יוסי: כותב קצר\n", encoding="utf-8")
    settings = _settings(learned_notes_file=str(learned_file))
    group = Group(group_jid=GROUP_JID, group_name="g", managed=True)
    group.last_summary_sync = datetime(2026, 1, 1, 9, 0)
    recorder = RecordingModel(reply="Dana: כותבת בציניות")

    status = await summarize_and_send_to_group(
        settings,
        _session_returning(_messages(20)),
        AsyncMock(),
        group,
        recorder.model,
        15,
    )

    assert status == "sent"
    learn_system, learn_user = recorder.calls[-1]
    assert "יוסי: כותב קצר" in learn_system and "Dana: הודעה 0" in learn_user
    saved = learned_file.read_text(encoding="utf-8")
    # The new note is added and the person who didn't write keeps theirs.
    assert "Dana: כותבת בציניות" in saved and "יוסי: כותב קצר" in saved


async def test_hebrew_only_output_rewrites_english_words():
    replies = iter(
        ["• יער שיתף פוסט מ-Instagram על Trump", "• יער שיתף פוסט מאינסטגרם על טראמפ"]
    )
    calls: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        request = messages[-1]
        assert isinstance(request, ModelRequest)
        calls.append(
            "".join(p.content for p in request.parts if isinstance(p, SystemPromptPart))
        )
        return ModelResponse(parts=[TextPart(next(replies))])

    result = await _generate(
        FunctionModel(respond),
        _settings(),
        "quick_summary.j2",
        "Yaar: https://instagram.com/p/x",
        hebrew_only=True,
        group_name="g",
    )

    assert result == "• יער שיתף פוסט מאינסטגרם על טראמפ"
    assert "no English letters" in calls[1]


async def test_hebrew_only_output_drops_english_the_rewrite_missed():
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart("• דנה שלחה https://example.com/a?b=1 על ה-API החדש")]
        )

    result = await _generate(
        FunctionModel(respond),
        _settings(),
        "quick_summary.j2",
        "דנה: שלום",
        hebrew_only=True,
        group_name="g",
    )

    assert result.startswith("• דנה שלחה על") and result.endswith("החדש")
    assert not summary_module.has_latin(result) and "https" not in result


async def test_prompts_ask_for_hebrew_only_and_keep_slang():
    recorder = RecordingModel()

    await summarize(recorder.model, _settings(), "g", _messages(3))

    system = recorder.calls[0][0]
    assert "Hebrew letters only" in system and "Never copy a link" in system
    assert "ספינים" in system and "API, GitHub" not in system


def _replies(*replies: tuple[str, str]):
    """
    FunctionModel that answers with (text, finish_reason) pairs in order and
    records the messages it was sent each time.
    """
    queue = list(replies)
    seen: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(list(messages))
        text, reason = queue.pop(0)
        return ModelResponse(parts=[TextPart(text)], finish_reason=reason)  # type: ignore[arg-type]

    return FunctionModel(respond), seen


async def test_cut_off_answer_is_continued_from_its_last_finished_point():
    model, seen = _replies(
        ("• דנה שאלה על הטיול\n• יוסי ענה שהוא\n• רותי הצי", "length"),
        ("• רותי הציעה לצאת מוקדם\n• כולם הסכימו", "stop"),
    )

    result = await _generate(
        model, _settings(), "quick_summary.j2", "דנה: שלום", group_name="g"
    )

    assert result == (
        "• דנה שאלה על הטיול\n• יוסי ענה שהוא\n• רותי הציעה לצאת מוקדם\n• כולם הסכימו"
    )
    # The model continues in the same conversation, from the finished points
    # only: the half-written last one is gone.
    assert len(seen) == 2
    history = seen[1]
    kept = history[-2]
    assert isinstance(kept, ModelResponse)
    assert [p.content for p in kept.parts if isinstance(p, TextPart)] == [
        "• דנה שאלה על הטיול\n• יוסי ענה שהוא"
    ]
    request = history[-1]
    assert isinstance(request, ModelRequest)
    assert any(
        isinstance(p, UserPromptPart) and "cut off" in str(p.content)
        for p in request.parts
    )


async def test_answer_still_cut_off_keeps_only_finished_points():
    model, seen = _replies(
        ("• א\n• ב חצ", "length"),
        ("• ב\n• ג חצ", "length"),
        ("• ג\n• ד חצ", "length"),
    )

    result = await _generate(
        model, _settings(), "quick_summary.j2", "דנה: שלום", group_name="g"
    )

    assert result == "• א\n• ב\n• ג"
    assert len(seen) == 3  # the first answer plus two continuations, no more


async def test_cut_off_paragraph_keeps_whole_sentences():
    model, _ = _replies(
        ("משפט ראשון. משפט שני. משפט של", "length"),
        ("משפט שלישי.", "stop"),
    )

    result = await _generate(
        model, _settings(), "brief_summary.j2", "דנה: שלום", group_name="g"
    )

    assert result == "משפט ראשון. משפט שני. משפט שלישי."


def test_parts_carry_the_end_of_the_previous_part_as_context():
    lines = [f"line {i:02d} " + "x" * 20 for i in range(12)]  # 28 chars each

    parts = pack_chunks_with_context(lines, max_chars=200, context_chars=60)

    assert len(parts) > 1
    assert all(len(p) <= 200 for p in parts)
    assert CONTEXT_START not in parts[0]
    covered = []
    for previous, part in zip(parts, parts[1:]):
        context, _, current = part.partition(CURRENT_START)
        assert context.startswith(CONTEXT_START)
        context_lines = context.strip().splitlines()[1:]
        # Context is the previous part's last whole lines.
        assert context_lines and previous.rstrip().endswith(context_lines[-1])
        assert len("\n".join(context_lines)) <= 60
        covered += current.strip().splitlines()
    first = parts[0].splitlines()
    # Every line is summarized exactly once, in order.
    assert first + covered == lines


def test_chat_that_fits_in_one_part_gets_no_context():
    assert pack_chunks_with_context(["a", "b"], max_chars=200, context_chars=60) == [
        "a\nb"
    ]


async def test_long_chat_parts_tell_the_model_about_the_context():
    recorder = RecordingModel()
    settings = _settings(summary_chunk_max_chars=1000, summary_chunk_context_chars=200)

    await summarize(recorder.model, settings, "group", _messages(60, text="x" * 40))

    partial_calls = [c for c in recorder.calls if "part " in c[0]]
    assert len(partial_calls) >= 2
    assert all(len(user) <= 1000 for _, user in partial_calls)
    first_system, first_user = partial_calls[0]
    assert CONTEXT_START not in first_user
    later_system, later_user = partial_calls[1]
    assert later_user.startswith(CONTEXT_START)
    assert CONTEXT_START in later_system and "already" in later_system


def test_context_must_leave_room_for_new_messages():
    with pytest.raises(ValueError, match="SUMMARY_CHUNK_CONTEXT_CHARS"):
        _settings(summary_chunk_max_chars=2000, summary_chunk_context_chars=1000)


def test_context_defaults_to_an_eighth_of_the_part_size():
    assert _settings().chunk_context_chars == 1500
    assert _settings(summary_chunk_max_chars=1000).chunk_context_chars == 125
    assert _settings(summary_chunk_context_chars=0).chunk_context_chars == 0
