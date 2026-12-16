import json
import unittest
from datetime import datetime, timedelta, timezone

from cagent import BaseAgent, Context, Tool
from cagent.storage import maybe_await
from cagent.stores import MemoryStore, SQLiteStore


LONG = "Guest A ordered a large latte. Guest B asked for an Americano. " * 30
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def counter(*, messages, tools, tool_choice=None):
    return sum(len(str(m["content"])) + 5 for m in messages) + len(tools) * 10


def scripted(*outputs):
    iterator = iter(outputs)

    async def model(*, messages, tools, tool_choice=None):
        return next(iterator)

    return model


def lookup(*, store, ctx, agent_cls):
    return LONG


class Quiet(BaseAgent):
    COMPRESSION_TOKEN_THRESHOLD = None
    COMPRESSION_TURN_THRESHOLD = None


class ToolAgent(Quiet):
    @classmethod
    def get_tools(cls, ctx):
        return {"lookup": Tool(lookup, "Look something up")}


def json_text(messages):
    return json.dumps(messages, ensure_ascii=False)


class RangeCompressionContract:
    def setUp(self):
        self.store = self.make_store()
        self.store.create_session("s", "u")

    async def at(self, hours, awaitable):
        """Await, then move the rows it saved to T0 + hours (keeping their order)."""
        before = {m["id"] for m in self.store.list_messages("s", include_deleted=True)}
        result = await awaitable
        # Rows the framework dated itself (a range summary placed after what it
        # covers) keep their time; only rows saved "now" are moved.
        new = [m for m in self.store.list_messages("s", include_deleted=True)
               if m["id"] not in before
               and datetime.fromisoformat(m["created_at"]) > T0 + timedelta(hours=hours)]
        for offset, message in enumerate(new):
            self.set_time(message["id"], T0 + timedelta(hours=hours, microseconds=offset))
        return result

    async def turn(self, text, hours, reply="ok", agent=Quiet, model=None):
        await self.at(hours, agent.run_turn(text, session_id="s", store=self.store, pipeline=[],
                                            model=model or scripted({"content": reply})))

    async def three_turns(self):
        await self.turn("old " + LONG, 0, "old reply")
        await self.turn("mid " + LONG, 10, "mid reply")
        await self.turn("new " + LONG, 20, "new reply")

    async def compress(self, since, model=None, hours=25, store=None, **kwargs):
        return await self.at(hours, BaseAgent.compress_session(
            session_id="s", store=store or self.store, count_tokens=counter,
            model=model or scripted({"content": "Range summary"}), since=since, **kwargs))

    def set_metadata(self, message_id, key, value):
        raise NotImplementedError

    def host_store(self):
        """The store as a host that tags rows a summary replaced with
        metadata.compressed_by = the summary id, the way Augentia's store does
        when the summary is saved."""
        contract = self

        class HostStore:
            def __getattr__(self, name):
                return getattr(contract.store, name)

            async def save_messages(self, session_id, messages):
                saved = await maybe_await(contract.store.save_messages(session_id, messages))
                for summary in saved:
                    if summary.get("name") in ("turn_summary", "range_summary"):
                        for replaced in summary["metadata"]["replaced_message_ids"]:
                            contract.set_metadata(replaced, "compressed_by", summary["id"])
                return saved

        return HostStore()

    def edit_summary(self, summary, content):
        """Edit a summary the way a host does: a new row at the same time, the
        old one soft-deleted with metadata.edited_to = the new id."""
        edited = dict(summary, id=f"edit_{summary['id']}", content=content,
                      deleted_at=None, metadata=dict(summary["metadata"]))
        self.store.save_messages("s", [edited])
        self.store.delete_message("s", summary["id"])
        self.set_metadata(summary["id"], "edited_to", edited["id"])
        return edited

    def contents(self, ctx):
        return [m["content"] for m in ctx.model_messages() if m["role"] != "system"]

    async def test_range_replaces_turns_after_since_and_keeps_older_history(self):
        await self.three_turns()
        requests = []

        async def summarizer(*, messages, tools, tool_choice=None):
            requests.append(messages)
            return {"content": "Range summary"}

        ctx = await self.compress(T0 + timedelta(hours=5), model=summarizer)
        self.assertTrue(ctx.compression_applied)
        self.assertEqual(ctx.compression_kind, "range")
        self.assertIsNone(ctx.compression_error)
        self.assertEqual(self.store.get_status("s"), "IDLE")

        # Summarizer: earlier history, marker, the range, then the instruction.
        sent = [m["content"] for m in requests[0]]
        marker = sent.index(BaseAgent.RANGE_COMPRESSION_MARKER)
        self.assertEqual(sent[marker - 2:marker], ["old " + LONG, "old reply"])
        self.assertEqual(sent[marker + 1:-1], ["mid " + LONG, "mid reply", "new " + LONG, "new reply"])
        self.assertEqual(sent[-1], BaseAgent.RANGE_COMPRESSION_INSTRUCTION)

        # The model now sees old history unchanged plus one summary.
        fresh = await Quiet.run_turn("next", session_id="s", store=self.store, pipeline=[],
                                     model=scripted({"content": "fine"}))
        self.assertEqual(self.contents(fresh)[:4], [
            "old " + LONG, "old reply",
            "Range summary", "next"])
        summary = next(m for m in self.store.list_messages("s") if m.get("name") == "range_summary")
        self.assertEqual(summary["role"], "user")
        self.assertEqual(len(summary["metadata"]["replaced_message_ids"]), 4)
        self.assertLess(summary["metadata"]["num_tokens_after"], summary["metadata"]["num_tokens_before"])
        # Originals are soft-deleted; turn_end marks stay.
        visible = [m["content"] for m in self.store.list_messages("s")]
        self.assertNotIn("mid reply", visible)
        self.assertEqual(sum(m.get("name") == "turn_end" for m in self.store.list_messages("s")), 4)

    async def test_since_inside_a_turn_starts_at_the_next_turn(self):
        await self.three_turns()
        # The mid turn began at hour 10, before since, so it stays.
        ctx = await self.compress((T0 + timedelta(hours=10, seconds=1)).isoformat())
        self.assertEqual(ctx.compression_kind, "range")
        contents = self.contents(ctx)
        self.assertIn("mid reply", contents)
        self.assertNotIn("new reply", contents)

    async def test_custom_instruction_replaces_the_default(self):
        await self.three_turns()
        seen = []

        async def summarizer(*, messages, tools, tool_choice=None):
            seen.append(messages[-1])
            return {"content": "Range summary"}

        await self.compress(T0 + timedelta(hours=5), model=summarizer, instruction="Only list orders.")
        await BaseAgent.compress_session(session_id="s", store=self.store, model=summarizer,
                                         count_tokens=counter, instruction="Whole, briefly.")
        self.assertEqual(seen, [{"role": "user", "content": "Only list orders."},
                                {"role": "user", "content": "Whole, briefly."}])

    async def test_since_at_history_start_replaces_everything_with_a_range(self):
        await self.three_turns()
        ctx = await self.compress(T0 - timedelta(hours=1))
        self.assertEqual(ctx.compression_kind, "range")
        self.assertEqual(self.contents(ctx), ["Range summary"])
        self.assertFalse(any(m.get("name") == "compression_completed"
                             for m in self.store.list_messages("s")))

    async def test_whole_summary_is_kept_when_since_reaches_into_it(self):
        await self.turn("old " + LONG, 0, "old reply")
        await self.at(1, BaseAgent.compress_session(
            session_id="s", store=self.store, count_tokens=counter,
            model=scripted({"content": "First summary"})))
        await self.turn("mid " + LONG, 10, "mid reply")
        await self.turn("new " + LONG, 20, "new reply")
        # Hour 5 lies inside the summarized part: only the turns after it go.
        ctx = await self.compress(T0 + timedelta(hours=5))
        self.assertEqual(ctx.compression_kind, "range")
        self.assertEqual(self.contents(ctx), ["First summary", "Range summary"])

    async def test_daily_compression_keeps_each_day(self):
        # Timeline of a real session: a whole-history summary from day 1, then
        # day 2 browsing, then the day 2 summary with since = day 2, 07:00.
        day1 = scripted({"content": "Day 1 diary"})
        day2 = scripted({"content": "Day 2 diary"})
        day3 = scripted({"content": "Day 3 diary"})
        await self.turn("d1 morning " + LONG, 8, "d1 reply")
        await self.compress(T0 + timedelta(hours=7), model=day1, hours=20)
        for hour in (32, 33, 44):
            await self.turn(f"d2 {hour} " + LONG, hour, f"d2 {hour} reply")
        ctx = await self.compress(T0 + timedelta(hours=31), model=day2, hours=44.5)
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_error)
        self.assertEqual(self.contents(ctx), ["Day 1 diary", "Day 2 diary"])
        for hour in (56, 68):
            await self.turn(f"d3 {hour} " + LONG, hour, f"d3 {hour} reply")
        ctx = await self.compress(T0 + timedelta(hours=55), model=day3, hours=68.5)
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_error)
        self.assertEqual(self.contents(ctx), ["Day 1 diary", "Day 2 diary", "Day 3 diary"])
        summaries = [m for m in self.store.list_messages("s") if m.get("name") == "range_summary"]
        self.assertEqual([m["content"] for m in summaries],
                         ["Day 1 diary", "Day 2 diary", "Day 3 diary"])

    async def test_daily_compression_after_a_whole_history_summary(self):
        # The case that went wrong: day 1 was a whole-history summary (mark).
        await self.turn("d1 " + LONG, 8, "d1 reply")
        await self.at(20, BaseAgent.compress_session(
            session_id="s", store=self.store, count_tokens=counter,
            model=scripted({"content": "Day 1 diary"})))
        for hour in (34, 44):
            await self.turn(f"d2 {hour} " + LONG, hour, f"d2 {hour} reply")
        ctx = await self.compress(T0 + timedelta(hours=31), hours=44.5,
                                  model=scripted({"content": "Day 2 diary"}))
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_error)
        self.assertEqual(self.contents(ctx), ["Day 1 diary", "Day 2 diary"])

    async def test_nothing_after_since_is_skipped(self):
        await self.three_turns()
        ctx = await self.compress(T0 + timedelta(hours=30))
        self.assertFalse(ctx.compression_applied)
        self.assertEqual(ctx.compression_skip_reason, "no completed turns since the given time")
        self.assertEqual(self.store.get_status("s"), "IDLE")

    async def test_range_with_tool_calls_and_earlier_turn_summary(self):
        await self.turn("old " + LONG, 0, "old reply")

        class Squash(ToolAgent):
            TURN_COMPRESSION_TOOL_CALL_THRESHOLD = 1
            COMPRESSION_MODEL = scripted({"content": "Turn digest"})

        await self.turn("look " + LONG, 10, agent=Squash, model=scripted(
            {"tool_calls": [{"id": "a", "name": "lookup", "arguments": {}}]}, {"content": "found"}))
        await self.turn("new " + LONG, 20, "new reply", agent=ToolAgent, model=scripted(
            {"tool_calls": [{"id": "b", "name": "lookup", "arguments": {}}]}, {"content": "done"}))
        ctx = await self.compress(T0 + timedelta(hours=5))
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_error)
        contents = self.contents(ctx)
        self.assertEqual(contents, ["old " + LONG, "old reply",
                                    "Range summary"])

    async def test_later_range_after_a_range_summary(self):
        await self.three_turns()
        await self.compress(T0 + timedelta(hours=5), model=scripted({"content": "First range"}))
        await self.turn("next " + LONG, 30, "next reply")
        # The first range summary covers from hour 10, written at hour 25. A since
        # after hour 10 keeps it, even though it was written later.
        ctx = await self.compress(T0 + timedelta(hours=11), hours=31,
                                  model=scripted({"content": "Second range"}))
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_error)
        self.assertEqual(self.contents(ctx), [
            "old " + LONG, "old reply", "First range",
            "Second range"])
        # since at or before what it covers (hour 10): folded into a new one.
        await self.turn("last " + LONG, 40, "last reply")
        ctx = await self.compress(T0 + timedelta(hours=10), hours=41,
                                  model=scripted({"content": "Merged"}))
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_error)
        self.assertEqual(self.contents(ctx), [
            "old " + LONG, "old reply", "Merged"])
        merged = next(m for m in self.store.list_messages("s") if m["content"] == "Merged")
        # The merged summary covers from the first range's start (hour 10).
        self.assertEqual(datetime.fromisoformat(merged["metadata"]["since"]),
                         T0 + timedelta(hours=10))

    async def test_edited_range_summary_reaching_the_end_is_folded_into_the_next_one(self):
        # The range runs to the end of the history, so nothing follows the
        # summary: it must still be dated after what it covers, or a turn added
        # later would sort before it and the next compression would miss it.
        await self.three_turns()
        host = self.host_store()
        ctx = await self.compress(T0 + timedelta(hours=5), hours=40, store=host,
                                  model=scripted({"content": "First range"}))
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_error)
        first = next(m for m in self.store.list_messages("s") if m.get("name") == "range_summary")
        # Dated 1µs after the range's last record (the new turn's turn_end), not
        # "now" (hour 40): nothing follows the range, it still takes its place.
        last_end = max(datetime.fromisoformat(m["created_at"])
                       for m in self.store.list_messages("s") if m.get("name") == "turn_end")
        self.assertEqual(datetime.fromisoformat(first["created_at"]),
                         last_end + timedelta(microseconds=1))
        edited = self.edit_summary(first, "First range (edited)")

        # A later turn sorts after the summary only if the summary kept its time.
        await self.turn("next " + LONG, 30, "next reply")
        # since reaches the edited summary, so the next compression folds it and
        # the newer turn into one summary.
        ctx = await self.compress(T0 + timedelta(hours=5), hours=35, store=host,
                                  model=scripted({"content": "Merged"}))
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_error)
        merged = next(m for m in self.store.list_messages("s") if m["content"] == "Merged")
        replaced = merged["metadata"]["replaced_message_ids"]
        # The edited copy is live: the merge replaced it, not the stale original.
        self.assertIn(edited["id"], replaced)
        self.assertNotIn(first["id"], replaced)
        # The edited copy was soft-deleted by the summary that replaced it.
        rows = {m["id"]: m for m in self.store.list_messages("s", include_deleted=True)}
        self.assertIsNotNone(rows[edited["id"]]["deleted_at"])
        self.assertEqual(rows[edited["id"]]["metadata"]["compressed_by"], merged["id"])
        # The edit chain still leads from the pre-edit row to the edited copy,
        # and nothing but the edit retired the pre-edit row.
        self.assertEqual(rows[first["id"]]["metadata"]["edited_to"], edited["id"])
        self.assertIsNotNone(rows[first["id"]]["deleted_at"])
        self.assertIsNone(rows[first["id"]]["metadata"].get("compressed_by"))

        # The model sees the merged summary once: after the history it kept, and
        # nothing of the older summaries or turns it replaced.
        self.assertEqual(self.contents(ctx), ["old " + LONG, "old reply", "Merged"])
        # A turn after the merge sorts after the summary, where it belongs.
        await self.turn("last " + LONG, 45, "last reply")
        fresh = await Quiet.run_turn("later", session_id="s", store=self.store, pipeline=[],
                                     model=scripted({"content": "fine"}))
        self.assertEqual(self.contents(fresh), [
            "old " + LONG, "old reply", "Merged", "last " + LONG, "last reply", "later", "fine"])
        self.assertEqual([m["content"] for m in self.store.list_messages("s")
                          if m.get("name") == "range_summary"], ["Merged"])

    async def step_limited_turn(self, text, hours):
        """A turn cut off by MAX_STEPS right after a tool call and its result."""

        class Limited(ToolAgent):
            MAX_STEPS = 1

        await self.turn(text, hours, agent=Limited, model=scripted(
            {"tool_calls": [{"id": f"s{hours}", "name": "lookup", "arguments": {}}]}))

    async def test_range_includes_step_limit_turns_even_as_the_last_turn(self):
        await self.turn("old " + LONG, 0, "old reply")
        await self.step_limited_turn("cut " + LONG, 10)
        await self.turn("mid " + LONG, 15, "mid reply")
        await self.step_limited_turn("last " + LONG, 20)
        ctx = await self.compress(T0 + timedelta(hours=5))
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_error)
        self.assertEqual(self.contents(ctx), ["old " + LONG, "old reply", "Range summary"])
        summary = next(m for m in self.store.list_messages("s") if m.get("name") == "range_summary")
        # Both step_limit turns (user, assistant call, tool result each) and
        # the completed one in between.
        self.assertEqual(len(summary["metadata"]["replaced_message_ids"]), 8)

    async def test_whole_history_compression_after_a_step_limit_turn(self):
        await self.turn("old " + LONG, 0, "old reply")
        await self.step_limited_turn("last " + LONG, 10)
        ctx = await self.compress(None, model=scripted({"content": "Whole summary"}))
        self.assertEqual(ctx.compression_kind, "session", ctx.compression_error)
        self.assertEqual(self.contents(ctx), ["Whole summary"])

    async def failed_turn(self, text, hours):
        async def broken(*, messages, tools, tool_choice=None):
            raise RuntimeError("provider down")

        with self.assertRaises(RuntimeError):
            await self.turn(text, hours, model=broken)
        self.store.set_status("s", "IDLE")

    async def cancelled_turn(self, text, hours):
        # A turn the host cancelled: its input, then a cancelled turn_end.
        await self.at(hours, self._save([
            {"role": "user", "type": "signal", "content": text},
            {"role": "mark", "name": "turn_end",
             "metadata": {"turn_id": f"c{hours}", "stop_reason": "cancelled"}}]))

    async def _save(self, messages):
        self.store.save_messages("s", messages)

    def ids(self, text):
        # (first, last) visible row ids of the turn whose input is text.
        rows = self.store.list_messages("s")
        first = next(i for i, m in enumerate(rows) if m["content"] == text)
        end = next(i for i in range(first + 1, len(rows)) if rows[i].get("name") == "turn_end")
        return rows[first]["id"], rows[end - 1]["id"]

    def users(self):
        return [m["content"].split(" ")[0] for m in self.store.list_messages("s")
                if m["role"] == "user"]

    async def test_failed_newest_turn_does_not_block_compression(self):
        await self.three_turns()
        await self.failed_turn("boom", 21)
        ctx = await self.compress(T0 + timedelta(hours=5))
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_skip_reason)
        # The failed turn is after the range: it stays, after the summary.
        self.assertEqual(self.users(), ["old", "Range", "boom"])
        self.assertEqual(self.store.get_status("s"), "IDLE")

    async def test_whole_history_compression_after_a_cancelled_newest_turn(self):
        await self.three_turns()
        await self.cancelled_turn("stopped", 21)
        ctx = await self.compress(None, model=scripted({"content": "Whole summary"}))
        self.assertEqual(ctx.compression_kind, "session", ctx.compression_skip_reason)
        # Through the last completed turn; the cancelled one stays after it.
        self.assertEqual(self.contents(ctx), ["Whole summary", "stopped"])

    async def test_nothing_completed_is_skipped_with_a_reason(self):
        await self.cancelled_turn("stopped", 1)
        ctx = await self.compress(None)
        self.assertFalse(ctx.compression_applied)
        self.assertEqual(ctx.compression_skip_reason, "no completed turns to compress yet")
        await self.turn("old " + LONG, 2, "old reply")
        await self.compress(None, model=scripted({"content": "Whole summary"}))
        ctx = await self.compress(None)
        self.assertEqual(ctx.compression_skip_reason, "no completed turns since the last compression")
        self.assertEqual(self.store.get_status("s"), "IDLE")

    async def test_cancelled_turns_inside_a_range_are_summarized(self):
        await self.turn("old " + LONG, 0, "old reply")
        await self.cancelled_turn("stopped", 5)
        await self.turn("mid " + LONG, 10, "mid reply")
        ctx = await self.compress(T0 + timedelta(hours=4))
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_skip_reason)
        self.assertEqual(self.users(), ["old", "Range"])

    async def test_until_stops_before_later_turns_and_places_the_summary_there(self):
        await self.three_turns()
        requests = []

        async def summarizer(*, messages, tools, tool_choice=None):
            requests.append(messages)
            return {"content": "Range summary"}

        ctx = await self.compress(T0 + timedelta(hours=5), model=summarizer,
                                  until=T0 + timedelta(hours=15))
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_skip_reason)
        # Only the mid turn; the summary sits where it was, before the new turn.
        self.assertEqual(self.users(), ["old", "Range", "new"])
        sent = json_text(requests[0])
        self.assertIn("mid reply", sent)
        self.assertNotIn("new reply", sent)
        fresh = await Quiet.run_turn("next", session_id="s", store=self.store, pipeline=[],
                                     model=scripted({"content": "fine"}))
        self.assertEqual(self.contents(fresh)[:5],
                         ["old " + LONG, "old reply", "Range summary", "new " + LONG, "new reply"])

    async def test_until_excludes_a_turn_not_ended_before_it(self):
        await self.three_turns()
        # The mid turn ends just after hour 10: until at hour 10 leaves it out.
        ctx = await self.compress(T0 + timedelta(hours=5), until=T0 + timedelta(hours=10))
        self.assertFalse(ctx.compression_applied)
        self.assertEqual(ctx.compression_skip_reason, "no completed turns between the given times")

    async def test_until_after_a_cancelled_turn_stops_at_the_completed_one_before(self):
        await self.turn("old " + LONG, 0, "old reply")
        await self.turn("mid " + LONG, 10, "mid reply")
        await self.cancelled_turn("stopped", 12)
        await self.turn("new " + LONG, 20, "new reply")
        ctx = await self.compress(T0 + timedelta(hours=5), until=T0 + timedelta(hours=15))
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_skip_reason)
        self.assertEqual(self.users(), ["old", "Range", "stopped", "new"])

    async def test_span_compresses_exactly_the_selected_turns(self):
        await self.three_turns()
        await self.cancelled_turn("stopped", 21)
        first, last = self.ids("mid " + LONG)
        requests = []

        async def summarizer(*, messages, tools, tool_choice=None):
            requests.append(messages)
            return {"content": "Range summary"}

        ctx = await self.compress(None, model=summarizer, span=(first, last))
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_skip_reason)
        self.assertEqual(self.users(), ["old", "Range", "new", "stopped"])
        sent = json_text(requests[0])
        self.assertIn("old reply", sent)       # earlier history, as context
        self.assertNotIn("new reply", sent)    # nothing after the span
        self.assertEqual(self.store.get_status("s"), "IDLE")

    async def test_span_may_contain_cancelled_turns_and_earlier_range_summaries(self):
        await self.turn("old " + LONG, 0, "old reply")
        await self.cancelled_turn("stopped", 5)
        await self.turn("mid " + LONG, 10, "mid reply")
        await self.turn("new " + LONG, 20, "new reply")
        first, _ = self.ids("stopped")
        _, last = self.ids("mid " + LONG)
        ctx = await self.compress(None, span=(first, last), model=scripted({"content": "First range"}))
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_skip_reason)
        self.assertEqual(self.users(), ["old", "First", "new"])
        summary = next(m for m in self.store.list_messages("s") if m.get("name") == "range_summary")
        _, last = self.ids("new " + LONG)
        ctx = await self.compress(None, span=(summary["id"], last),
                                  model=scripted({"content": "Second range"}))
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_skip_reason)
        self.assertEqual(self.users(), ["old", "Second"])

    async def test_span_that_is_not_whole_completed_turns_is_refused(self):
        await self.turn("old " + LONG, 0, "old reply")
        await self.turn("mid " + LONG, 10, "mid reply")
        await self.cancelled_turn("stopped", 12)
        old_first, old_last = self.ids("old " + LONG)
        mid_first, mid_last = self.ids("mid " + LONG)
        _, stop_last = self.ids("stopped")
        before = [m["id"] for m in self.store.list_messages("s")]
        for span, reason in (
            ((old_last, mid_last), "whole turns only"),          # starts mid-turn
            ((old_first, mid_first), "whole turns only"),        # ends mid-turn
            ((old_first, stop_last), "did not complete normally"),
            ((old_first, "nope"), "not in this session"),
        ):
            with self.subTest(span=span):
                ctx = await self.compress(None, span=span)
                self.assertFalse(ctx.compression_applied)
                self.assertIn(reason, ctx.compression_skip_reason)
        self.assertEqual([m["id"] for m in self.store.list_messages("s")], before)
        self.assertEqual(self.store.get_status("s"), "IDLE")

    async def test_invalid_arguments(self):
        await self.three_turns()
        for kwargs in ({"since": datetime(2026, 1, 1)}, {"since": "yesterday"},
                       {"since": T0, "instruction": " "},
                       {"until": T0}, {"since": T0, "until": T0},
                       {"since": T0, "until": datetime(2026, 1, 2)},
                       {"since": T0, "span": ("a", "b")},
                       {"span": ("a",)}, {"span": "ab"}, {"span": ("a", "")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                await BaseAgent.compress_session(session_id="s", store=self.store,
                                                 model=scripted(), **kwargs)

    async def test_failed_summary_keeps_history(self):
        await self.three_turns()
        ctx = await self.compress(T0 + timedelta(hours=5), model=scripted({"content": LONG * 20}))
        self.assertFalse(ctx.compression_applied)
        self.assertIn("did not reduce", ctx.compression_error)
        self.assertIn("mid reply", self.contents(ctx))
        self.assertIn("mid reply", [m["content"] for m in self.store.list_messages("s")])


    # ---- a session left FAILED by its last turn -------------------------------

    async def test_failed_session_can_be_compressed(self):
        await self.three_turns()
        self.store.set_status("s", "FAILED")
        ctx = await self.compress(T0 + timedelta(hours=5))
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_skip_reason)
        # The summary replaced the range, so the failure is stale now.
        self.assertEqual(self.store.get_status("s"), "IDLE")

    async def test_failed_session_stays_failed_when_nothing_is_compressed(self):
        await self.cancelled_turn("stopped", 1)
        self.store.set_status("s", "FAILED")
        ctx = await self.compress(None)
        self.assertFalse(ctx.compression_applied)
        # Nothing changed, so the failure the user was told about still stands.
        self.assertEqual(self.store.get_status("s"), "FAILED")
        self.assertTrue(ctx.compression_skip_reason)

    async def test_failed_session_stays_failed_when_compression_fails(self):
        await self.three_turns()
        self.store.set_status("s", "FAILED")
        ctx = await self.compress(T0 + timedelta(hours=5), model=scripted({"content": LONG * 20}))
        self.assertFalse(ctx.compression_applied)
        self.assertIn("did not reduce", ctx.compression_error)
        self.assertEqual(self.store.get_status("s"), "FAILED")
        self.assertIn("mid reply", self.contents(ctx))

    async def test_running_session_is_refused(self):
        await self.three_turns()
        self.store.set_status("s", "RUNNING")
        with self.assertRaisesRegex(ValueError, "idle session"):
            await self.compress(T0 + timedelta(hours=5))
        self.assertEqual(self.store.get_status("s"), "RUNNING")

    async def test_skipped_compression_on_an_idle_session_stays_idle(self):
        await self.cancelled_turn("stopped", 1)
        ctx = await self.compress(None)
        self.assertFalse(ctx.compression_applied)
        self.assertEqual(self.store.get_status("s"), "IDLE")

    # ---- a window that holds only range summaries (a dispatching host) ----

    async def summaries_only(self):
        """One live turn, then three days each summarised into a range summary
        (originals soft-deleted, as a host store does when the summary is
        saved). After hour 0 the session has no turn of its own."""
        host = self.host_store()
        await self.turn("old " + LONG, 0, "old reply")
        for n, hours in enumerate((10, 20, 30), start=1):
            await self.turn(f"day{n} " + LONG, hours, f"day{n} reply")
            await self.at(hours + 1, BaseAgent.compress_session(
                session_id="s", store=host, count_tokens=counter,
                model=scripted({"content": f"Day {n}"}), since=T0 + timedelta(hours=hours - 1)))
        return host

    def summary_rows(self):
        return [m for m in self.store.list_messages("s") if m.get("name") == "range_summary"]

    def live_contents(self):
        """Live non-mark contents in stored order (what the next turn sees)."""
        return [m["content"] for m in self.store.list_messages("s") if m["role"] != "mark"]

    async def test_since_until_over_summaries_only_ends_on_a_summary(self):
        await self.summaries_only()
        before = {m["content"]: m for m in self.summary_rows()}
        self.assertEqual(list(before), ["Day 1", "Day 2", "Day 3"])
        ctx = await self.compress(T0 + timedelta(hours=12), hours=40,
                                  until=T0 + timedelta(hours=25),
                                  model=scripted({"content": "Week"}))
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_error or ctx.compression_skip_reason)
        # Day 1's summary is dated by what it covers (hour 10), before since, so
        # it stays; Day 2 is inside the window and is what gets replaced.
        rows = {m["content"]: m for m in self.summary_rows()}
        self.assertEqual(rows["Week"]["metadata"]["replaced_message_ids"], [before["Day 2"]["id"]])
        # The new summary takes Day 2's place: right after it, before Day 3.
        self.assertLess(before["Day 2"]["created_at"], rows["Week"]["created_at"])
        self.assertLess(rows["Week"]["created_at"], rows["Day 3"]["created_at"])
        self.assertEqual(self.live_contents(), ["old " + LONG, "old reply", "Day 1", "Week", "Day 3"])

    async def test_since_without_until_over_summaries_only(self):
        await self.summaries_only()
        ctx = await self.compress(T0 + timedelta(hours=12), hours=40,
                                  model=scripted({"content": "Week"}))
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_error or ctx.compression_skip_reason)
        self.assertEqual(self.live_contents(), ["old " + LONG, "old reply", "Day 1", "Week"])

    async def test_until_equal_to_a_summary_time_excludes_it(self):
        await self.summaries_only()
        day2 = next(m for m in self.summary_rows() if m["content"] == "Day 2")
        until = datetime.fromisoformat(day2["created_at"])
        ctx = await self.compress(T0 + timedelta(hours=12), hours=40,
                                  until=until)
        # Day 2's summary is the only candidate and `until` does not exceed
        # it; Day 1 is before since. Nothing qualifies.
        self.assertFalse(ctx.compression_applied)
        self.assertEqual(ctx.compression_skip_reason, "no completed turns between the given times")

    async def test_window_with_a_turn_still_ends_on_the_turn(self):
        # Day 1 summarised, Day 2 still a live turn, Day 2's summary not
        # written yet: the turn is preferred over any summary in the window.
        host = self.host_store()
        await self.turn("old " + LONG, 0, "old reply")
        await self.turn("day1 " + LONG, 10, "day1 reply")
        await self.at(11, BaseAgent.compress_session(
            session_id="s", store=host, count_tokens=counter,
            model=scripted({"content": "Day 1"}), since=T0 + timedelta(hours=9)))
        await self.turn("day2 " + LONG, 20, "day2 reply")
        await self.turn("day3 " + LONG, 30, "day3 reply")
        # A summary inside the window (Day 3's), with live turns around it.
        await self.at(31, BaseAgent.compress_session(
            session_id="s", store=host, count_tokens=counter,
            model=scripted({"content": "Day 3"}), since=T0 + timedelta(hours=29)))
        ctx = await self.compress(T0 + timedelta(hours=12), hours=40)
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_error or ctx.compression_skip_reason)
        merged = next(m for m in self.summary_rows() if m["content"] == "Range summary")
        day3 = next(m for m in self.summary_rows() if m["content"] == "Day 3")
        # Ends on the live day2 turn: day2's rows are replaced, Day 3's
        # summary (later in the window) is not reached by the fallback.
        replaced = merged["metadata"]["replaced_message_ids"]
        replaced_contents = [m["content"] for m in self.store.list_messages("s", include_deleted=True)
                             if m["id"] in replaced]
        self.assertIn("day2 reply", replaced_contents)
        self.assertNotIn(day3["id"], replaced)
        self.assertEqual(self.live_contents(),
                         ["old " + LONG, "old reply", "Day 1", "Range summary", "Day 3"])

    async def test_turn_before_the_window_does_not_block_the_range(self):
        # Regression: a completed turn before `since` was once remembered as
        # the end candidate and then failed `last < first`, refusing a range
        # that lay entirely after it.
        await self.three_turns()
        # since just after "mid" began; until after "new": both turns are in.
        ctx = await self.compress(T0 + timedelta(hours=10, seconds=1), hours=25,
                                  until=T0 + timedelta(hours=21))
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_error or ctx.compression_skip_reason)
        # Only "new" is inside the window; "mid" began before since and stays.
        self.assertEqual(self.live_contents(), ["old " + LONG, "old reply", "mid " + LONG, "mid reply",
                                               "Range summary"])

    async def test_deleted_summary_does_not_hide_the_live_one(self):
        # An edited summary leaves its soft-deleted predecessor at the same
        # created_at; sorted first by id, it once kept the live copy from
        # being recognised as a summary segment.
        await self.three_turns()
        host = self.host_store()
        ctx = await self.compress(T0 + timedelta(hours=5), hours=25, store=host,
                                  model=scripted({"content": "First range"}))
        self.assertEqual(ctx.compression_kind, "range", ctx.compression_error)
        first = next(m for m in self.store.list_messages("s") if m.get("name") == "range_summary")
        # The edited copy sorts BEFORE the original: give it the smaller id.
        edited = dict(first, id="0-edited-" + first["id"], content="First range (edited)",
                      deleted_at=None, metadata=dict(first["metadata"]))
        self.store.save_messages("s", [edited])
        self.store.delete_message("s", first["id"])
        self.set_metadata(first["id"], "edited_to", edited["id"])
        # Both rows now share created_at; the deleted original must not
        # stop the live edited copy from being a summary segment, nor make
        # the following turn part of a segment that starts at the summary.
        await self.turn("next " + LONG, 30, "next reply")
        ctx = Context("s")
        ctx.add_messages(self.store.list_messages("s", include_deleted=True))
        segments = BaseAgent.compression_segments(ctx)
        summaries = [seg for seg in segments if seg["range_summary"]]
        self.assertEqual([seg["first_id"] for seg in summaries], [edited["id"]])
        turn_segments = [seg for seg in segments if not seg["range_summary"]]
        self.assertEqual(turn_segments[-1]["first_id"],
                         next(m["id"] for m in self.store.list_messages("s") if m["content"] == "next " + LONG))
        self.assertEqual(turn_segments[-1]["time"], T0 + timedelta(hours=30))
        # And since+until can end on the live summary.
        picked = BaseAgent.select_compression_range(ctx, T0 + timedelta(hours=5),
                                                    T0 + timedelta(hours=31))
        self.assertIsNotNone(picked, ctx.compression_skip_reason)


class MemoryRangeCompressionTests(RangeCompressionContract, unittest.IsolatedAsyncioTestCase):
    def make_store(self):
        return MemoryStore()

    def set_time(self, message_id, stamp):
        self.store._messages[message_id]["created_at"] = stamp.isoformat(timespec="microseconds")

    def set_metadata(self, message_id, key, value):
        row = self.store._messages[message_id]
        row["metadata"] = {**row["metadata"], key: value}


class SQLiteRangeCompressionTests(RangeCompressionContract, unittest.IsolatedAsyncioTestCase):
    def make_store(self):
        store = SQLiteStore()
        store.initialize()
        self.addCleanup(store.close)
        return store

    def set_time(self, message_id, stamp):
        with self.store._connection:
            self.store._connection.execute("UPDATE messages SET created_at=? WHERE id=?",
                                          (stamp.isoformat(timespec="microseconds"), message_id))

    def set_metadata(self, message_id, key, value):
        with self.store._connection:
            row = self.store._connection.execute(
                "SELECT metadata FROM messages WHERE id=?", (message_id,)).fetchone()
            metadata = {**json.loads(row["metadata"]), key: value}
            self.store._connection.execute("UPDATE messages SET metadata=? WHERE id=?",
                                          (json.dumps(metadata, ensure_ascii=False), message_id))


if __name__ == "__main__":
    unittest.main()
