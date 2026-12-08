import os, sys
from rua_harness.runtime import card as _card
from rua_harness.runtime import llm as _llm

_orig_sp = _card.system_prompt
_var = os.environ.get("RUA_PROMPT_VARIANT", "adaptive_arm")
def _patched_sp(bench, variant=None):
    return _orig_sp(bench, variant=variant or _var)
_card.system_prompt = _patched_sp


def decide_thinking(messages, history_efforts):
    asst_idxs = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    turn_idx = len(asst_idxs)

    # 1. Initial grounding & strategy planning (Turn 0 & Turn 1)
    if turn_idx == 0:
        return "low", "init_grounding_t0"
    if turn_idx == 1:
        return "low", "init_plan_t1"

    last_asst = asst_idxs[-1]
    recent_tool_text = "\n".join(
        str(m.get("content") or "") for m in messages[last_asst + 1:] if m.get("role") == "tool"
    )
    last_asst_code = ""
    for tc in (messages[last_asst].get("tool_calls") or []):
        last_asst_code += str((tc.get("function") or {}).get("arguments") or "")

    # Count consecutive trailing turns with zero physical motion
    stall_turns = 0
    for k in range(len(asst_idxs) - 1, -1, -1):
        start_i = asst_idxs[k] + 1
        end_i = asst_idxs[k + 1] if k + 1 < len(asst_idxs) else len(messages)
        t_out = "\n".join(str(m.get("content") or "") for m in messages[start_i:end_i] if m.get("role") == "tool")
        if ("Move: at " in t_out) or ("Grip:" in t_out) or ("Homing:" in t_out):
            break
        stall_turns += 1

    prev_effort = history_efforts[-1] if history_efforts else "none"

    # 2. Anti-overthinking fuse: if thinking stalled >= 4 consecutive turns with zero motion, force fast execution
    if stall_turns >= 4 and prev_effort == "low":
        return "none", f"anti_overthink_fuse(stall={stall_turns})"

    # 3. Deterministic hardware / perception / code anomaly escalation -> 1 System-2 recovery turn
    anomaly_rules = [
        ("code_error", ("Traceback", "TypeError:", "ValueError:", "AttributeError:", "NameError:", "SyntaxError:")),
        ("ik_or_blocked", ("NOT reachable", "BLOCKED", "elbow straight", "stopped short", "not getting closer", "out of reach", "Refused")),
        ("grasp_fail_or_slip", ("closed fully", "slipped out", "gap between the fingers changed")),
        ("empty_perception", ("nothing found", "[] (")),
    ]
    for kind, keys in anomaly_rules:
        if any(k in recent_tool_text for k in keys):
            return "low", f"anomaly:{kind}"

    # Post-release non-completion: released held object but episode did not end with SUCCESS
    ever_held = any("holding" in str(m.get("content") or "") for m in messages[:last_asst] if m.get("role") == "tool")
    just_opened = ("Grip: open" in recent_tool_text) or ("gripper('open')" in last_asst_code) or ('gripper("open")' in last_asst_code)
    if ever_held and just_opened:
        return "low", "anomaly:release_not_done"

    # Non-thinking stall recovery (after 4 consecutive non-moving turns)
    if stall_turns >= 4 and prev_effort == "none":
        return "low", f"stall_escalate(stall={stall_turns})"

    # 4. Routine execution -> fast System-1 non-thinking!
    return "none", "routine_fast"


_orig_body = _llm.Gateway.body
_orig_ask = _llm.Gateway.ask

def _adaptive_body(self, messages, tools):
    hist = getattr(self, "_adaptive_efforts", None)
    if hist is None:
        hist = []
        self._adaptive_efforts = hist
    rc_hist = getattr(self, "_adaptive_rcs", None)
    if rc_hist is None:
        rc_hist = []
        self._adaptive_rcs = rc_hist

    effort, trigger = decide_thinking(messages, hist)
    hist.append(effort)

    # DeepSeek API requirement: in thinking mode (effort != "none"), every assistant message
    # after the last user message MUST carry "reasoning_content" (original text or "" for fast turns).
    out_msgs = messages
    if effort != "none":
        last_user = -1
        for i, m in enumerate(messages):
            if m.get("role") == "user":
                last_user = i
        # Map assistant message indices across the full conversation to saved reasoning_content
        asst_count = 0
        patched = []
        for i, m in enumerate(messages):
            if m.get("role") == "assistant":
                saved_rc = rc_hist[asst_count] if asst_count < len(rc_hist) else ""
                asst_count += 1
                if i > last_user and "reasoning_content" not in m:
                    m = dict(m)
                    m["reasoning_content"] = saved_rc
            patched.append(m)
        out_msgs = patched

    body = _orig_body(self, out_msgs, tools)
    body["reasoning_effort"] = effort
    body["max_tokens"] = 4096 if effort != "none" else 2048
    self.log({"kind": "adaptive_think", "turn": len(hist) - 1, "effort": effort, "trigger": trigger})
    return body

def _adaptive_ask(self, messages, tools, *, deadline, stop=lambda: False):
    reply = _orig_ask(self, messages, tools, deadline=deadline, stop=stop)
    rc_hist = getattr(self, "_adaptive_rcs", None)
    if rc_hist is None:
        rc_hist = []
        self._adaptive_rcs = rc_hist
    rc_hist.append(reply.reasoning or "")
    return reply

_llm.Gateway.body = _adaptive_body
_llm.Gateway.ask = _adaptive_ask

from rua_harness.benches.run import main
raise SystemExit(main())
