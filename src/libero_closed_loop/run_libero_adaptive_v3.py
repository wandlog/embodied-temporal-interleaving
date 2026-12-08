import os, sys
from rua_harness.runtime import card as _card
from rua_harness.runtime import conversation as _conv
from rua_harness.runtime import llm as _llm

_orig_sp = _card.system_prompt
_var = os.environ.get("RUA_PROMPT_VARIANT", "adaptive_v3")
def _patched_sp(bench, variant=None):
    return _orig_sp(bench, variant=variant or _var)
_card.system_prompt = _patched_sp

# --- CORE FIX: Permanently pack thinking into assistant.content (immutable, append-only) ---
# Survives BOTH low->none switches AND robot.look() new-user boundaries, AND preserves Prefix Cache!
_orig_asst = _conv.Conversation.assistant
def _packed_asst(self, text, calls, blocks=None, reasoning=None):
    if reasoning and reasoning.strip():
        packed = f"[Thinking]\n{reasoning.strip()}\n[/Thinking]"
        text = f"{packed}\n{text}" if (text and text.strip()) else packed
    # Do NOT store a separate message["reasoning"] field (prevents token duplication & cache churn)
    return _orig_asst(self, text, calls, blocks=blocks, reasoning=None)
_conv.Conversation.assistant = _packed_asst


def decide_thinking_v3(messages, history_triggers, state):
    asst_idxs = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    turn_idx = len(asst_idxs)

    # 1. Turn 0: initial visual grounding (~180 rtok, sets clean find+measure target)
    if turn_idx == 0:
        return "low", "init_grounding_t0"

    last_asst = asst_idxs[-1]
    tail = messages[last_asst + 1:]
    recent_tool_text = "\n".join(str(m.get("content") or "") for m in tail if m.get("role") == "tool")
    last_asst_code = ""
    for tc in (messages[last_asst].get("tool_calls") or []):
        last_asst_code += str((tc.get("function") or {}).get("arguments") or "")

    # Check whether the last turn performed any physical robot motion/grip
    last_did_motion = ("Move: at " in recent_tool_text) or ("Grip:" in recent_tool_text) or ("Homing:" in recent_tool_text)

    # Count consecutive trailing turns with zero physical motion
    stall_turns = 0
    for k in range(len(asst_idxs) - 1, -1, -1):
        s_i = asst_idxs[k] + 1
        e_i = asst_idxs[k + 1] if k + 1 < len(asst_idxs) else len(messages)
        t_out = "\n".join(str(m.get("content") or "") for m in messages[s_i:e_i] if m.get("role") == "tool")
        if ("Move: at " in t_out) or ("Grip:" in t_out) or ("Homing:" in t_out):
            break
        stall_turns += 1

    # Detect current holding status
    currently_holding = ("Grip: closed on" in recent_tool_text) or ("gripper closed, holding" in recent_tool_text)
    ever_held_before = any(
        ("Grip: closed on" in str(m.get("content") or "")) or ("holding" in str(m.get("content") or ""))
        for m in messages[:last_asst] if m.get("role") == "tool"
    )
    just_opened = ("Grip: open" in recent_tool_text) or ("gripper('open')" in last_asst_code) or ('gripper("open")' in last_asst_code)
    if currently_holding:
        state["holding"] = True
    elif just_opened or ("closed fully" in recent_tool_text) or ("slipped out" in recent_tool_text):
        state["holding"] = False

    prev_trig = history_triggers[-1] if history_triggers else ""

    # 2. Deterministic hardware / perception / code anomalies -> System-2 recovery
    anomaly_rules = [
        ("code_error", ("Traceback", "TypeError:", "ValueError:", "AttributeError:", "NameError:", "SyntaxError:", "IndexError:")),
        ("ik_or_blocked", ("NOT reachable", "BLOCKED", "elbow straight", "stopped short", "not getting closer", "out of reach", "Refused")),
        ("grasp_fail_or_slip", ("closed fully", "slipped out", "gap between the fingers changed")),
        ("empty_perception", ("nothing found", "[] (")),
    ]
    for kind, keys in anomaly_rules:
        if any(k in recent_tool_text for k in keys):
            return "low", f"anomaly:{kind}"

    if ever_held_before and just_opened:
        return "low", "anomaly:release_not_done"

    # Anomaly follow-through: if previous turn recovered from grasp/IK anomaly only by looking/measuring (no motion),
    # grant 1 follow-through thinking turn so the actual retry action is planned with thinking (capped to 1 follow-through).
    if prev_trig in ("anomaly:grasp_fail_or_slip", "anomaly:ik_or_blocked") and not last_did_motion:
        return "low", "anomaly_followup"

    # 3. Proactive Phase-Gated Decision Boundaries
    # (a) First 3D Thing# measurement -> geometry & grasp-strategy plan
    if ("Thing#" in recent_tool_text) and not state.get("did_first_measure_plan"):
        state["did_first_measure_plan"] = True
        return "low", "phase:first_measure_plan"

    # (b) Fresh wrist view while NOT yet holding -> pre-grasp alignment & rim offset decision
    # Check both tool output ("picture attached: wrist") and user image caption
    recent_user_text = ""
    for m in tail:
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):
                recent_user_text += " ".join(str(p.get("text") or "") for p in c if isinstance(p, dict))
            else:
                recent_user_text += str(c or "")
    has_fresh_wrist = (
        ("picture attached: wrist" in recent_tool_text)
        or ("wrist" in recent_user_text.lower())
        or ("look('wrist'" in last_asst_code)
        or ('look("wrist"' in last_asst_code)
    )
    if has_fresh_wrist and not state.get("holding") and prev_trig != "phase:wrist_pregrasp":
        return "low", "phase:wrist_pregrasp"

    # (c) First grasp confirmation -> plan lift + transport + place trajectory
    if ("Grip: closed on" in recent_tool_text) and not state.get("did_post_grasp_plan"):
        state["did_post_grasp_plan"] = True
        return "low", "phase:post_grasp_plan"

    # 4. Sparse stall breakout (NO anti-overthinking ping-pong oscillation!)
    if stall_turns in (4, 8, 12):
        return "low", f"stall_breakout(stall={stall_turns})"

    # 5. Routine execution -> fast System-1 (reads full [Thinking] notes from assistant.content!)
    return "none", "routine_fast"


_orig_body = _llm.Gateway.body

def _adaptive_body_v3(self, messages, tools):
    trigs = getattr(self, "_v3_triggers", None)
    if trigs is None:
        trigs = []
        self._v3_triggers = trigs
    state = getattr(self, "_v3_state", None)
    if state is None:
        state = {}
        self._v3_state = state

    effort, trigger = decide_thinking_v3(messages, trigs, state)
    trigs.append(trigger)

    # DeepSeek API schema rule: when effort != "none", every assistant message after the last
    # user message must include the "reasoning_content" key. Since the full reasoning is ALREADY
    # packed permanently into assistant.content, pass reasoning_content="" (zero token duplication,
    # zero HTTP 400, preserves KV prefix cache!).
    out_msgs = messages
    if effort != "none":
        last_user = -1
        for i, m in enumerate(messages):
            if m.get("role") == "user":
                last_user = i
        patched = []
        for i, m in enumerate(messages):
            if m.get("role") == "assistant" and i > last_user and "reasoning_content" not in m:
                m = dict(m)
                m["reasoning_content"] = ""
            patched.append(m)
        out_msgs = patched

    body = _orig_body(self, out_msgs, tools)
    body["reasoning_effort"] = effort
    body["max_tokens"] = 4096 if effort != "none" else 2048
    self.log({"kind": "adaptive_think", "turn": len(trigs) - 1, "effort": effort, "trigger": trigger})
    return body

_llm.Gateway.body = _adaptive_body_v3

from rua_harness.benches.run import main
raise SystemExit(main())
