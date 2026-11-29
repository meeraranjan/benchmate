"""A terminal stand-in for the HUD: prints what BenchMate does and takes typed commands.

    uv run python -m app.main --mode mock --console

Anything you type goes to the orchestrator exactly as the HUD's /command would send it
("agree", "stop", "continue", "pass me a motor", ...). A number answers the open question
with that choice. Lines starting with "/" are console commands (see HELP).
"""

from __future__ import annotations

import asyncio
import os
import sys

from app.contracts import Event, EventType

HELP = """commands:  agree | stop | continue | done | never mind | pass me a <motor|wheel|tool> | <any text>
           1, 2, ...  answer the open question with that choice
           /state  /estop  /resume  /reset  /hand on  /hand off  /help  /quit"""

GREY, YELLOW, RED, GREEN, CYAN, BOLD, RESET = "\033[90m", "\033[33m", "\033[31m", "\033[32m", "\033[36m", "\033[1m", "\033[0m"


class Console:
    def __init__(self, session, mode: str, *, verbose: bool = False, colour: bool | None = None) -> None:
        self.s = session
        self.mode = mode
        self.verbose = verbose
        self.colour = sys.stdout.isatty() if colour is None else colour
        self._labels: dict[str, str] = {}  # frame id -> last label printed
        self._own_chats: set[int] = set()  # user chat events this console published

    # ---- output --------------------------------------------------------------------------

    def _c(self, colour: str, text: str) -> str:
        return f"{colour}{text}{RESET}" if self.colour else text

    def format(self, event: Event) -> str | None:
        """One line (or None to skip) for a bus event."""
        p, t = event.payload, event.type
        if t == EventType.CHAT:
            if p.get("role") == "robot":
                return self._c(BOLD + CYAN, f"robot> {p['text']}")
            return None if event.id in self._own_chats else f"you ({p.get('source')})> {p['text']}"
        if t == EventType.PHASE:
            return self._c(GREEN, f"[phase] {p['from']} -> {p['to']}") + self._c(GREY, f"  ({p['reason']})")
        if t == EventType.QUESTION:
            if p.get("resolved"):
                return None
            choices = "  ".join(f"{i}) {c}" for i, c in enumerate(p["choices"], 1))
            return self._c(YELLOW, f"[question] {p['text']}   {choices}")
        if t == EventType.CONTRACT:
            if p.get("agreed"):
                return self._c(GREEN, "[contract] agreed")
            return self._c(YELLOW, f"[contract] me: {p['robot_scope']} | you: {p['human_scope']} | "
                                   f"say: {', '.join(p['hooks'])}   -> type 'agree' to start")
        if t == EventType.TASK:
            frame, op = p["frame"], p["op"]
            if op == "update" and self._labels.get(frame["id"]) == frame["label"]:
                return None
            self._labels[frame["id"]] = frame["label"]
            return f"[task] {op} {frame['label']} ({frame['status']})"
        if t == EventType.SKILL:
            args = p["args"].get("label") or p["args"].get("bin") or ""
            if p["phase"] == "start":
                return self._c(GREY, f"[skill] {p['tool']} {args} ...")
            r = p["result"] or {}
            colour = GREEN if r.get("success") else RED
            return self._c(colour, f"[skill] {p['tool']} {args} -> {r.get('code')} ({p['ms'] / 1000:.1f} s)"
                                   f"{'  INTERRUPTED' if p.get('interrupted') else ''}")
        if t == EventType.INVENTORY:
            item = p["item"]
            return self._c(GREY, f"[inventory] {item['id']}: {p.get('from') or 'new'} -> {item['status']} ({p['reason']})")
        if t == EventType.SAFETY:
            return self._c(RED if p["state"] in ("trip", "estop") else GREEN, f"[safety] {p['state']}: {p['reason']}")
        if t == EventType.LOG:
            level = p.get("level", "info")
            if level == "info" and not (self.verbose or event.source == "planner"):
                return None  # planner lines (Gemini timing and cost) always show
            colour = {"warn": YELLOW, "error": RED}.get(level, GREY)
            return self._c(colour, f"[{event.source} {level}] {p['text']}")
        return None

    async def print_events(self) -> None:
        # Replay what already happened (e.g. turn 0), then follow live. No await between the
        # replay and the subscription, so no event can fall in between.
        last = 0
        for event in list(self.s.bus.history):
            self._print(event)
            last = event.id
        async for event in self.s.bus.subscribe():
            if event.id > last:
                self._print(event)

    def _print(self, event: Event) -> None:
        line = self.format(event)
        if line:
            print(line, flush=True)

    def state_summary(self) -> str:
        state = self.s.orchestrator.get_state()
        stack = " > ".join(f["label"] + ("" if f["status"] == "active" else f" ({f['status']})") for f in state["task_stack"]) or "empty"
        items = ", ".join(f"{i['id']}={i['status']}" for i in state["inventory"]) or "none"
        m = state["metrics"]
        return (f"phase {state['phase']} | stack: {stack} | holding: {state['holding'] or 'nothing'}\n"
                f"inventory: {items}\n"
                f"safety: {'motion allowed' if state['safety']['motion_allowed'] else 'HELD'}, trips {state['safety']['trips']} | "
                f"sorted {m['parts_sorted']}, tasks done {m['tasks_done']}, model calls {m['model_calls']}, "
                f"~${m.get('est_cost_usd', 0):.3f}")

    # ---- input ---------------------------------------------------------------------------

    async def handle(self, line: str) -> bool:
        """Run one typed line. Returns False when the console should quit."""
        line = line.strip()
        if not line:
            return True
        o = self.s.orchestrator
        if line.startswith("/"):
            word, _, rest = line[1:].partition(" ")
            if word in ("quit", "exit", "q"):
                return False
            if word == "help":
                print(HELP)
            elif word == "state":
                print(self.state_summary())
            elif word == "estop":
                await o.on_estop()
            elif word == "resume":
                await o.on_resume()
            elif word == "reset":
                await o.on_reset()
            elif word == "hand":
                if self.mode == "real":
                    print("/hand is for mock and sim only")
                else:
                    self.s.safety.inject(rest.strip() in ("on", "in", "1", "true"))
            else:
                print(f"unknown command /{word}\n{HELP}")
            return True
        question = o.question
        if question and line.isdigit() and 1 <= int(line) <= len(question["choices"]):
            line = question["choices"][int(line) - 1]
        # The HUD publishes the user's chat (AGENTS.md §5.6); in console mode the console does.
        event = self.s.bus.publish(EventType.CHAT, "hud", {"role": "user", "text": line, "source": "text"})
        self._own_chats.add(event.id)
        await o.on_command(line, "text")
        return True

    async def read_input(self) -> None:
        """Read lines from stdin until /quit (or end of input) without blocking the loop."""
        loop = asyncio.get_running_loop()
        lines: asyncio.Queue[str | None] = asyncio.Queue()
        fd = sys.stdin.fileno()
        pending = b""

        def readable() -> None:
            # Read the raw bytes and split lines ourselves. sys.stdin.readline() would pull every
            # waiting line into Python's buffer but return only one, and the fd would not signal
            # again: pasted (or piped) lines got stuck until more input arrived.
            nonlocal pending
            data = os.read(fd, 65536)
            if not data:
                if pending:
                    lines.put_nowait(pending.decode(errors="replace"))
                    pending = b""
                lines.put_nowait(None)
                return
            pending += data
            while b"\n" in pending:
                line, pending = pending.split(b"\n", 1)
                lines.put_nowait(line.decode(errors="replace"))

        loop.add_reader(fd, readable)
        try:
            while True:
                line = await lines.get()
                if line is None:  # end of input (a pipe ran out): keep the app running
                    loop.remove_reader(fd)
                    await asyncio.Event().wait()
                if not await self.handle(line):
                    return
        finally:
            try:
                loop.remove_reader(fd)
            except (ValueError, OSError):
                pass

    async def run(self) -> None:
        print(HELP, flush=True)
        printer = asyncio.create_task(self.print_events())
        try:
            await self.read_input()
        finally:
            printer.cancel()
