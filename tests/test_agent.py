import asyncio
import json
import unittest

from cagent import BaseAgent, Context, Tool, ToolError, execute_tool_call
from cagent.stores import MemoryStore


def call(call_id="c", name="menu", arguments=None):
    return {"id": call_id, "name": name, "arguments": arguments if arguments is not None else {}}


def scripted(*outputs):
    iterator = iter(outputs)

    async def model(*, messages, tools, tool_choice=None):
        return next(iterator)

    return model


def menu(*, store, ctx, agent_cls):
    assert store.list_messages(ctx.session_id)[-1]["tool_calls"]
    return {"coffees": ["拿铁", "美式"]}


class CoffeeAgent(BaseAgent):
    @classmethod
    def get_tools(cls, ctx):
        return {"menu": Tool(menu, "查询菜单")}


class AgentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.store = MemoryStore()
        self.store.create_session("s", "u")

    async def run_agent(self, model, **kwargs):
        return await CoffeeAgent.run_turn(
            kwargs.pop("input_message", "hello"), session_id="s",
            store=self.store, pipeline=[], model=model, **kwargs)

    async def test_full_tool_turn(self):
        requests = []

        async def model(*, messages, tools, tool_choice=None):
            requests.append(messages)
            self.assertEqual(tools[0]["name"], "menu")
            if len(requests) == 1:
                return {"tool_calls": [call()]}
            self.assertEqual(json.loads(messages[-1]["content"])["coffees"], ["拿铁", "美式"])
            return {"content": "今天有拿铁和美式。"}

        ctx = await CoffeeAgent.run_turn("菜单", session_id="s", store=self.store,
                                         pipeline=[], model=model)
        self.assertEqual(ctx.reply, "今天有拿铁和美式。")
        self.assertEqual(ctx.step_index, 2)
        self.assertEqual(self.store.get_status("s"), "IDLE")
        self.assertEqual([m["role"] for m in self.store.list_messages("s") if m["role"] != "mark"],
                         ["user", "assistant", "tool", "assistant"])
        self.assertEqual(ctx.model_messages(), Context(
            "s", messages=self.store.list_messages("s"),
            system_prompt=ctx.system_prompt).model_messages())
        with self.assertRaises(TypeError):
            CoffeeAgent()

    async def test_tools_receive_agent_subclass_and_shared_turn_dependencies(self):
        received = []

        def identify(*, store, ctx, agent_cls):
            received.append((agent_cls, store, ctx))
            return agent_cls.__name__

        async def identify_async(*, store, ctx, agent_cls):
            await asyncio.sleep(0)
            return identify(store=store, ctx=ctx, agent_cls=agent_cls)

        class ParentAgent(BaseAgent):
            @classmethod
            def identify_bound(cls, *, store, ctx, agent_cls):
                assert cls is agent_cls
                return identify(store=store, ctx=ctx, agent_cls=agent_cls)

            @classmethod
            def get_tools(cls, ctx):
                return {"sync": Tool(identify), "async": Tool(identify_async),
                        "bound": Tool(cls.identify_bound)}

        class ChildAgent(ParentAgent):
            pass

        ctx = await ChildAgent.run_turn(
            "Who are you?", session_id="s", store=self.store, pipeline=[],
            model=scripted({"tool_calls": [call(name, name) for name in ("sync", "async", "bound")]},
                           {"content": "done"}))
        self.assertEqual(len(received), 3)
        for agent_cls, store, tool_ctx in received:
            self.assertIs(agent_cls, ChildAgent)
            self.assertIs(store, self.store)
            self.assertIs(tool_ctx, ctx)
        self.assertEqual([m["content"] for m in ctx.model_messages() if m["role"] == "tool"],
                         ["ChildAgent"] * 3)

    async def test_backlog_stays_outside_active_turn_and_next_turn_reloads_history(self):
        started, release = asyncio.Event(), asyncio.Event()
        batch = [{"sender_id": "a", "content": "hello"}]
        requests = []

        async def model(*, messages, tools, tool_choice=None):
            requests.append(messages)
            started.set()
            await release.wait()
            return {"content": ""}

        task = asyncio.create_task(self.run_agent(model, input_message=batch))
        await asyncio.wait_for(started.wait(), 2)
        batch[:] = [{"sender_id": "b", "content": "拿铁"}, {"sender_id": "c", "content": "美式"}]
        release.set()
        first = await task
        self.assertIsNone(first.reply)
        second = await self.run_agent(model, input_message=batch)
        self.assertNotEqual(first.turn_id, second.turn_id)
        self.assertEqual(json.loads(requests[0][1]["content"])["messages"][0]["sender_id"], "a")
        users = [m for m in requests[1] if m["role"] == "user"]
        self.assertEqual(len(users), 2)
        self.assertEqual(json.loads(users[-1]["content"])["messages"], batch)

    async def test_tool_dispatch_reports_expected_errors_as_text(self):
        async def order(*, size, store, ctx, agent_cls):
            if size != "large":
                raise ToolError("只剩大杯")
            return {"size": size, "session": ctx.session_id}

        registry = {"order": Tool(order)}
        ctx = Context("s")
        cases = [
            (call(name="missing"), "未知工具"),
            (call(name="order"), "参数不匹配"),
            (call(name="order", arguments={"size": "large", "ctx": {}}), "保留字段"),
            (call(name="order", arguments={"size": "large", "store": {}}), "保留字段"),
            (call(name="order", arguments={"size": "large", "agent_cls": "Other"}), "保留字段"),
            (call(name="order", arguments={"size": "small"}), "只剩大杯"),
        ]
        for tool_call, fragment in cases:
            with self.subTest(name=tool_call["name"], arguments=tool_call["arguments"]):
                result = await execute_tool_call(
                    tool_call, registry, self.store, ctx, agent_cls=CoffeeAgent)
                self.assertIn(fragment, result["content"])
                self.assertEqual(result["type"], "extra")
        result = await execute_tool_call(call(name="order", arguments={"size": "large"}),
                                         registry, self.store, ctx, agent_cls=CoffeeAgent)
        self.assertEqual(json.loads(result["content"]), {"size": "large", "session": "s"})

    async def test_executor_skips_calls_after_stop_but_keeps_pairing(self):
        executed = []

        def act(*, store, ctx, agent_cls):
            executed.append(True)
            ctx.stop("completed")
            return "done"

        tools = {"act": Tool(act)}
        ctx = Context("s")
        first = await execute_tool_call(call("a", "act"), tools, self.store, ctx, agent_cls=BaseAgent)
        second = await execute_tool_call(call("b", "act"), tools, self.store, ctx, agent_cls=BaseAgent)
        self.assertEqual(executed, [True])
        self.assertEqual(first["content"], "done")
        self.assertEqual(first["type"], "extra")
        self.assertIn("未执行", second["content"])
        self.assertEqual(second["tool_call_id"], "b")
        self.assertEqual(second["type"], "extra")

    async def test_handler_sees_its_tool_call_on_ctx(self):
        seen = []

        async def act(*, store, ctx, agent_cls, size):
            seen.append(ctx.current_tool_call)
            return "ok"

        def failing(*, store, ctx, agent_cls):
            raise ToolError("no")

        tools = {"act": Tool(act), "fail": Tool(failing)}
        ctx = Context("s")
        await execute_tool_call(call("a", "act", {"size": "L"}), tools, self.store, ctx, agent_cls=BaseAgent)
        self.assertEqual(seen, [{"id": "a", "name": "act", "arguments": {"size": "L"}}])
        self.assertIsNone(ctx.current_tool_call)  # cleared after the handler
        await execute_tool_call(call("b", "fail"), tools, self.store, ctx, agent_cls=BaseAgent)
        self.assertIsNone(ctx.current_tool_call)  # cleared on ToolError too

        # A full turn: the issuing assistant message is already stored and has an id.
        self.store.create_session("s2", "u")

        def find(*, store, ctx, agent_cls):
            call_id = ctx.current_tool_call["id"]
            issuer = next(m for m in reversed(ctx.messages) if m["role"] == "assistant"
                          and any(c["id"] == call_id for c in m.get("tool_calls") or []))
            seen.append(issuer.get("id"))
            return "found"

        await BaseAgent.run_turn("go", session_id="s2", store=self.store, tools={"find": Tool(find)},
                                 model=scripted({"tool_calls": [call("t1", "find")]}, {"content": "done"}))
        stored = [m for m in self.store.list_messages("s2") if m["role"] == "assistant" and m.get("tool_calls")]
        self.assertEqual(seen[-1], stored[0]["id"])
        self.assertIsNotNone(seen[-1])

    async def test_typed_tool_error_stays_extra(self):
        async def rejected(*, store, ctx, agent_cls):
            raise ToolError("检索失败")

        result = await execute_tool_call(call(name="recall"), {"recall": Tool(rejected, result_type="memory")},
                                         self.store, Context("s"), agent_cls=BaseAgent)
        self.assertEqual(result["type"], "extra")
        self.assertIn("检索失败", result["content"])

    async def test_interrupt_during_model_skips_tools_and_hides_draft(self):
        for has_tools in (True, False):
            with self.subTest(has_tools=has_tools):
                async def model(*, messages, tools, tool_choice=None):
                    self.store.set_status("s", "INTERRUPTED")
                    return {"content": "draft", "tool_calls": [call()] if has_tools else []}

                ctx = await self.run_agent(model)
                self.assertEqual(ctx.stop_reason, "interrupted")
                self.assertIsNone(ctx.reply)
                self.assertEqual(self.store.get_status("s"), "INTERRUPTED")
                if has_tools:
                    self.assertIn("未执行", ctx.model_messages()[-1]["content"])
                ctx.model_messages()

    async def test_interrupt_finishes_current_tool_and_skips_remaining(self):
        started, release = asyncio.Event(), asyncio.Event()
        executed = []

        async def slow(*, number, store, ctx, agent_cls):
            started.set()
            await release.wait()
            executed.append(number)
            return {"done": number}

        class SlowAgent(BaseAgent):
            @classmethod
            def get_tools(cls, ctx):
                return {"slow": Tool(slow)}

        task = asyncio.create_task(SlowAgent.run_turn(
            "order", session_id="s", store=self.store, pipeline=[], model=scripted({"tool_calls": [
                call("first", "slow", {"number": 1}), call("second", "slow", {"number": 2})]})))
        await asyncio.wait_for(started.wait(), 2)
        self.store.set_status("s", "INTERRUPTED")
        release.set()
        ctx = await task
        self.assertEqual(executed, [1])
        self.assertEqual(ctx.stop_reason, "interrupted")
        self.assertIn("未执行", ctx.model_messages()[-1]["content"])
        ctx.model_messages()

    async def test_unexpected_tool_failure_is_not_retried(self):
        def broken(*, store, ctx, agent_cls):
            raise RuntimeError("connection lost after action")

        class BrokenAgent(BaseAgent):
            @classmethod
            def get_tools(cls, ctx):
                return {"broken": Tool(broken)}

        with self.assertRaisesRegex(RuntimeError, "connection lost"):
            await BrokenAgent.run_turn("order", session_id="s", store=self.store, pipeline=[],
                                       model=scripted({"tool_calls": [call(name="broken")]}))
        self.assertEqual(self.store.get_status("s"), "FAILED")
        self.assertEqual(self.store.list_messages("s")[-2]["role"], "assistant")
        self.assertEqual(self.store.list_messages("s")[-1]["metadata"]["stop_reason"], "failed")
        self.assertEqual(self.store.list_messages("s")[-1]["metadata"]["error"],
                         {"type": "RuntimeError", "message": "connection lost after action", "step": 1})
        with self.assertRaisesRegex(ValueError, "recovery"):
            await self.run_agent(scripted({"content": "unsafe retry"}))
        self.assertEqual(len(self.store.list_messages("s")), 3)

    async def test_model_failure_is_recorded_on_turn_end(self):
        calls = 0

        async def model(*, messages, tools, tool_choice=None):
            nonlocal calls
            calls += 1
            if calls == 1:
                return {"tool_calls": [call()], "usage": {"prompt_tokens": 10}}
            raise ConnectionError("gateway returned 502")

        with self.assertRaisesRegex(ConnectionError, "502"):
            await self.run_agent(model)
        end = self.store.list_messages("s")[-1]
        self.assertEqual(end["name"], "turn_end")
        self.assertEqual(end["metadata"]["stop_reason"], "failed")
        self.assertEqual(end["metadata"]["error"],
                         {"type": "ConnectionError", "message": "gateway returned 502", "step": 2})
        self.assertEqual(end["metadata"]["usage"], [{"prompt_tokens": 10}])

    async def test_long_error_message_is_truncated(self):
        async def model(*, messages, tools, tool_choice=None):
            raise RuntimeError("x" * 5000)

        with self.assertRaises(RuntimeError):
            await self.run_agent(model)
        error = self.store.list_messages("s")[-1]["metadata"]["error"]
        self.assertEqual(len(error["message"]), BaseAgent.ERROR_MESSAGE_LIMIT + 1)
        self.assertTrue(error["message"].endswith("…"))
        self.assertEqual(error["step"], 1)

    async def test_describe_error_can_be_overridden(self):
        class RedactingAgent(CoffeeAgent):
            @classmethod
            def describe_error(cls, exc, ctx):
                return {"type": type(exc).__name__, "message": "[redacted]", "step": ctx.step_index}

        async def model(*, messages, tools, tool_choice=None):
            raise RuntimeError("api key sk-secret rejected")

        with self.assertRaises(RuntimeError):
            await RedactingAgent.run_turn("hi", session_id="s", store=self.store,
                                          pipeline=[], model=model)
        self.assertEqual(self.store.list_messages("s")[-1]["metadata"]["error"]["message"], "[redacted]")

    async def test_successful_turn_has_no_error(self):
        await self.run_agent(scripted({"content": "好的"}))
        self.assertNotIn("error", self.store.list_messages("s")[-1]["metadata"])

    async def test_step_limit_preserves_tool_pairing(self):
        class LimitedAgent(CoffeeAgent):
            MAX_STEPS = 1

        ctx = await LimitedAgent.run_turn("hello", session_id="s", store=self.store, pipeline=[],
                                          model=scripted({"tool_calls": [call()]}))
        self.assertEqual(ctx.stop_reason, "step_limit")
        self.assertIsNone(ctx.reply)
        self.assertEqual(ctx.model_messages()[-1]["tool_call_id"], "c")
        ctx.model_messages()

    async def test_step_reminder_on_last_tool_result_from_the_configured_step(self):
        class RemindedAgent(CoffeeAgent):
            STEP_REMINDER_AT = 2
            STEP_REMINDER = "该休息了。"

            @classmethod
            def get_tools(cls, ctx):
                return {"menu": Tool(lambda *, store, ctx, agent_cls: {"coffees": ["拿铁", "美式"]}, "查询菜单")}

        ctx = await RemindedAgent.run_turn("hello", session_id="s", store=self.store, pipeline=[], model=scripted(
            {"tool_calls": [call("a")]},                       # step 1: below the threshold
            {"tool_calls": [call("b"), call("c")]},            # step 2: only the last result gets it
            {"tool_calls": [call("d")]},                       # step 3: still reminded
            {"content": "好的，休息。"}))                       # step 4: no tools, nothing added
        self.assertEqual(ctx.reply, "好的，休息。")
        tools = {m["tool_call_id"]: m["content"] for m in self.store.list_messages("s") if m["role"] == "tool"}
        self.assertFalse(tools["a"].endswith("该休息了。"))
        self.assertFalse(tools["b"].endswith("该休息了。"))
        self.assertTrue(tools["c"].endswith("\n\n该休息了。"))
        self.assertTrue(tools["d"].endswith("\n\n该休息了。"))
        self.assertEqual(json.loads(tools["c"].rsplit("\n\n", 1)[0])["coffees"], ["拿铁", "美式"])
        # The model sees the reminder in the next request.
        self.assertTrue(ctx.model_messages()[-2]["content"].endswith("该休息了。"))

    async def test_step_reminder_is_off_by_default_and_validated(self):
        await self.run_agent(scripted({"tool_calls": [call()]}, {"content": "done"}))
        self.assertNotIn("休息", "".join(m["content"] for m in self.store.list_messages("s") if m["role"] == "tool"))
        for bad in (0, -1, True, "3"):
            class Bad(CoffeeAgent):
                STEP_REMINDER_AT = bad
            with self.assertRaisesRegex(ValueError, "STEP_REMINDER_AT"):
                await Bad.run_turn("hello", session_id="s", store=self.store, pipeline=[], model=scripted())

    async def test_step_reminder_also_follows_a_skipped_call_at_the_limit(self):
        class Tight(CoffeeAgent):
            MAX_STEPS = 1
            STEP_REMINDER_AT = 1
            STEP_REMINDER = "该休息了。"

        ctx = await Tight.run_turn("hello", session_id="s", store=self.store, pipeline=[],
                                   model=scripted({"tool_calls": [call()]}))
        self.assertEqual(ctx.stop_reason, "step_limit")
        last = [m for m in self.store.list_messages("s") if m["role"] == "tool"][-1]
        self.assertTrue(last["content"].endswith("该休息了。"))

    async def test_tool_limit_stops_running_tools_but_lets_the_model_wrap_up(self):
        ran, asked = [], []

        class Limited(CoffeeAgent):
            MAX_STEPS = 6
            TOOL_LIMIT_AT = 2
            TOOL_LIMIT_MESSAGE = "收尾吧。"
            STEP_REMINDER_AT = 1
            STEP_REMINDER = "该休息了。"

            @classmethod
            def get_tools(cls, ctx):
                return {"menu": Tool(lambda *, store, ctx, agent_cls: ran.append(ctx.step_index) or "菜单", "查询菜单")}

            @classmethod
            async def approve_tool_call(cls, store, ctx, tool_call, tool):
                asked.append(tool_call["id"])

        ctx = await Limited.run_turn("hello", session_id="s", store=self.store, pipeline=[], model=scripted(
            {"tool_calls": [call("a")]},                    # step 1: runs
            {"tool_calls": [call("b"), call("c")]},         # step 2: limit reached, nothing runs
            {"content": "今天先到这里。"}))                  # step 3: the reply
        self.assertEqual((ctx.stop_reason, ctx.reply), ("completed", "今天先到这里。"))
        self.assertEqual(ran, [1])
        self.assertEqual(asked, ["a"])  # limited calls never reach approval
        tools = {m["tool_call_id"]: m["content"] for m in self.store.list_messages("s") if m["role"] == "tool"}
        self.assertEqual(tools, {"a": "菜单\n\n该休息了。", "b": "收尾吧。", "c": "收尾吧。"})

    async def test_tool_limit_keeps_max_steps_as_the_hard_stop(self):
        class Stubborn(CoffeeAgent):
            MAX_STEPS = 3
            TOOL_LIMIT_AT = 1

        ctx = await Stubborn.run_turn("hello", session_id="s", store=self.store, pipeline=[], model=scripted(
            *[{"tool_calls": [call(f"x{n}")]} for n in range(5)]))
        self.assertEqual((ctx.stop_reason, ctx.step_index), ("step_limit", 3))
        contents = [m["content"] for m in self.store.list_messages("s") if m["role"] == "tool"]
        self.assertEqual(contents, [BaseAgent.TOOL_LIMIT_MESSAGE] * 3)
        self.assertEqual(BaseAgent.TOOL_LIMIT_MESSAGE,
                         "你的这一轮工作调用次数已达到上限，请收尾。如有未完成工作可记录待下一轮工作完成")

    async def test_tool_limit_is_off_by_default_and_validated(self):
        self.assertIsNone(BaseAgent.TOOL_LIMIT_AT)
        for name, value in (("TOOL_LIMIT_AT", 0), ("TOOL_LIMIT_AT", True), ("TOOL_LIMIT_MESSAGE", " ")):
            bad = type("Bad", (CoffeeAgent,), {name: value})
            with self.assertRaisesRegex(ValueError, name):
                await bad.run_turn("hello", session_id="s", store=self.store, pipeline=[], model=scripted())

    async def test_step_reminder_placeholders(self):
        class Counted(CoffeeAgent):
            MAX_STEPS = 8
            TOOL_LIMIT_AT = 5
            STEP_REMINDER_AT = 2
            STEP_REMINDER = "还有{remain_steps_to_limit}步就会强制让你停下了（第{step}步，离结束{remain_steps_to_max}步，{unknown}）"

            @classmethod
            def get_tools(cls, ctx):
                return {"menu": Tool(lambda *, store, ctx, agent_cls: "菜单", "查询菜单")}

        await Counted.run_turn("hello", session_id="s", store=self.store, pipeline=[], model=scripted(
            *[{"tool_calls": [call(f"s{n}")]} for n in range(1, 5)], {"content": "收工"}))
        tools = {m["tool_call_id"]: m["content"] for m in self.store.list_messages("s") if m["role"] == "tool"}
        self.assertEqual(tools["s1"], "菜单")
        # Read on the next step: after step 2, steps 3 and 4 can still run tools before step 5.
        self.assertEqual(tools["s2"], "菜单\n\n还有2步就会强制让你停下了（第2步，离结束5步，{unknown}）")
        self.assertTrue(tools["s3"].endswith("还有1步就会强制让你停下了（第3步，离结束4步，{unknown}）"))
        self.assertTrue(tools["s4"].endswith("还有0步就会强制让你停下了（第4步，离结束3步，{unknown}）"))

    async def test_remain_steps_to_limit_falls_back_to_max_steps(self):
        ctx = Context("s", max_steps=6)
        ctx.step_index = 2
        self.assertEqual(BaseAgent.step_reminder_values(ctx),
                         {"step": 2, "remain_steps_to_limit": 3, "remain_steps_to_max": 3})

    async def test_max_steps_none_does_not_stop_the_turn(self):
        """MAX_STEPS = None: a tool-calling model runs past 32 steps until a tool stops it."""
        ran = []

        def stop_after(count):
            def handler(*, store, ctx, agent_cls):
                ran.append(ctx.step_index)
                if len(ran) >= count:
                    ctx.stop("completed")
                return "ok"
            return handler

        class Unbounded(CoffeeAgent):
            MAX_STEPS = None

            @classmethod
            def get_tools(cls, ctx):
                return {"menu": Tool(stop_after(60), "查询菜单")}

        ctx = await Unbounded.run_turn("hello", session_id="s", store=self.store, pipeline=[],
                                       model=scripted(*[{"tool_calls": [call(f"s{n}")]}
                                                        for n in range(1, 61)]))
        self.assertEqual(ctx.stop_reason, "completed")
        self.assertEqual(ctx.step_index, 60)
        self.assertEqual(ran, list(range(1, 61)))
        # Well past the default limit of 32, and the loop stopped on the tool's
        # ctx.stop, not on a step count.
        self.assertEqual(self.store.get_status("s"), "IDLE")

    async def test_max_steps_none_makes_step_reminders_unlimited(self):
        ctx = Context("s", max_steps=None)
        ctx.step_index = 5
        self.assertEqual(BaseAgent.step_reminder_values(ctx),
                         {"step": 5, "remain_steps_to_limit": "unlimited",
                          "remain_steps_to_max": "unlimited"})
        # TOOL_LIMIT_AT still bounds the steps that can run tools.
        class Limited(BaseAgent):
            TOOL_LIMIT_AT = 8

        self.assertEqual(Limited.step_reminder_values(ctx),
                         {"step": 5, "remain_steps_to_limit": 2, "remain_steps_to_max": "unlimited"})

    async def test_max_steps_is_validated(self):
        for bad in (0, -1, True, "8", 1.5):
            class Bad(CoffeeAgent):
                MAX_STEPS = bad
            with self.assertRaisesRegex(ValueError, "max_steps"):
                await Bad.run_turn("hello", session_id="s", store=self.store,
                                   pipeline=[], model=scripted())

    async def test_reused_call_id_is_rejected_before_tool_execution(self):
        await self.run_agent(scripted({"tool_calls": [call()]}, {"content": "done"}))
        with self.assertRaisesRegex(ValueError, "reused"):
            await self.run_agent(scripted({"tool_calls": [call()]}))
        self.assertEqual(sum(m["role"] == "tool" for m in self.store.list_messages("s")), 1)
        self.assertEqual(self.store.get_status("s"), "FAILED")

    async def test_concurrent_sessions_do_not_share_context(self):
        self.store.create_session("other", "u")
        arrived, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def model(*, messages, tools, tool_choice=None):
            calls.append(messages)
            if len(calls) == 2:
                arrived.set()
            await release.wait()
            return {"content": messages[-1]["content"]}

        tasks = [asyncio.create_task(BaseAgent.run_turn(
            sid, session_id=sid, store=self.store, pipeline=[], model=model)) for sid in ("s", "other")]
        await asyncio.wait_for(arrived.wait(), 2)
        release.set()
        results = await asyncio.gather(*tasks)
        self.assertEqual([ctx.reply for ctx in results], ["s", "other"])
        self.assertNotEqual(results[0].turn_id, results[1].turn_id)

    async def test_cancellation_updates_status_and_propagates(self):
        started = asyncio.Event()

        async def waiting(*, messages, tools, tool_choice=None):
            started.set()
            await asyncio.Event().wait()

        task = asyncio.create_task(self.run_agent(waiting))
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.store.get_status("s"), "INTERRUPTED")
        result = await self.run_agent(scripted({"content": "next"}))
        self.assertEqual(result.reply, "next")
