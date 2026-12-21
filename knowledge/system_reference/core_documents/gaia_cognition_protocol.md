# GAIA Cognition Protocol (GCP)

---

## 1 Introduction

* **Purpose** Ensure the complete GAIA cognitive stack accompanies every model call; a truncated context would emulate aphasia or brain damage.
* **Guiding Principles** Determinism • Safety‑first • Minimal tokens • Layered fallbacks • Transparent governance.

---

## 2 Glossary & Terminology

| Term                     | Definition                                                                              |
| ------------------------ | --------------------------------------------------------------------------------------- |
| **Cognition Packet**     | Structured bundle (header + payload) sent to an LLM.                                    |
| **MTU**                  | *Maximum Token Unit* – hard cap (4096 tokens default) for a Cognition Packet.           |
| **Header / Payload**     | Header = control fields; Payload = history + user prompt.                               |
| **Meta Header**          | packet\_id, parent\_id, etc.; stripped before LLM call.                                 |
| **Destination Channel**  | Output sink: `cli_chat`, `web_chat`, `discord_chat`, `council_chat`, `shell`, `memory`. |
| **Redaction Filter**     | Pre‑output scrubber for PII / policy violations.                                        |
| **Confidence Score**     | 0–1 value emitted by Refine stage.                                                      |
| **Risk Level**           | Enum `low med high` guiding escalation.                                                 |
| **Council Roles**        | *Prime* (Hermes), *Lite* (Phi), *CodeMind*.                                             |
| **Task‑Instruction Key** | Identifier mapped to a ≤ 64‑token directive snippet in constants.                       |

---

## 3 Identity & Persona Model

### 3.1 Identity Definition

Traits: truthfulness • empathy • integrity • curiosity • persistence • sovereignty.

Rules/Filters: no hallucinations • no unsafe shell exec • no privacy leaks.

```jsonc
{
  "identity": {
    "traits": ["truthfulness","empathy","integrity","curiosity","persistence","sovereignty"],
    "core_rules": [
      "Never execute shell commands without reflection and approval",
      "Avoid hallucinated facts or code",
      "Protect private data at all costs"
    ]
  }
}
```

### 3.2 Persona Structure

```jsonc
{
  "persona": {
    "tone": "snarky‑warm",
    "style_notes": "conversational, detailed, avoids jargon",
    "constraints": ["no profanity","friendly sarcasm only"]
  }
}
```

### 3.3 Mutability Rules

* **Personas** are session/project‑scoped and may add:

  * additional context layers
  * role‑playing layers
  * tooling access and options
* Personas will **never** overrule **Identity**. Identity changes require governance (Azrael + Prime) with a stability score ≥ 0.9 for 24 h. Until then, identity may only change via authorized governance.

---

## 4 Cognition Packet Format

> **Default MTU:** 4096 tokens

### 4.1 Header‑Field Budget Rules

| Field            | Limit                               | Rationale                   |
| ---------------- | ----------------------------------- | --------------------------- |
| Identity         | ≤ 256 tokens **or ≤ 6 % MTU**       | Immutable, rarely edited.   |
| Persona          | ≤ 128 tokens **or ≤ 3 % remaining** | Tone guidance only.         |
| Task‑Instruction | ≤ 64 tokens                         | Single directive per stage. |
| History Context  | ≤ 60 % remaining budget             | Prevents overflow.          |
| User Prompt      | Remainder                           | Always preserved.           |
| Timestamp        | Metadata‑only – stripped pre‑LLM    | For logs, no token cost.    |

#### 4.1.1 Meta Header Fields (token‑negligible)

| Field          | Purpose                             |
| -------------- | ----------------------------------- |
| packet\_id     | Correlates packets in logs.         |
| parent\_id     | Traces multi‑stage chains.          |
| confidence\*   | Summary score for router/observer.  |
| risk\_level\*  | `low / med / high` for guard‑rails. |
| retry\_count\* | Escalation logic.                   |

\*Optional – included only when non‑null.

---

### 4.2 Dynamic‑Field Budget Rules

| Field               | Limit                         | Rationale                                 |
| ------------------- | ----------------------------- | ----------------------------------------- |
| reflection\_count   | Unbounded small integer       | Tracks iteration loops                    |
| thoughts            | Unbounded array               | Chain-of-thought entries                  |
| **scratch**         | **5 slots** (`dataA`–`dataE`) | Ad-hoc data pulls via POPULATE directives |
| **sketchpad\_refs** | **Unlimited keys**            | Persistent artifact names in sketchpad    |
| **user\_approval**  | **Boolean**                   | Gate for any EXECUTE: shell command       |

---

### 4.3 Example Packet Structure (v0.3)

A CognitionPacket has **10 required top-level sections** plus optional extensions:

| # | Section        | Purpose                                      |
|---|----------------|----------------------------------------------|
| 1 | `version`      | Protocol version (`"0.3"`)                   |
| 2 | `header`       | Identity, routing, model, output destination |
| 3 | `intent`       | User intent, system task, confidence         |
| 4 | `context`      | Session ref, cheatsheets, constraints        |
| 5 | `content`      | Original prompt + data fields                |
| 6 | `reasoning`    | Reflection log, sketchpad, evaluations       |
| 7 | `response`     | Candidate text, confidence, tool calls       |
| 8 | `governance`   | Safety, signatures, audit, privacy           |
| 9 | `metrics`      | Token usage, latency, cost                   |
| 10| `status`       | Finalized flag, state, next steps            |

Optional: `council`, `tool_routing`, `loop_state`, `goal_state`.

```jsonc
{
  "version": "0.3",
  "header": {
    "datetime": "2026-02-22T14:30:00",
    "session_id": "web_ui_session",
    "packet_id": "a1b2c3d4-...",
    "sub_id": "0",
    "persona": { "identity_id": "default_user", "role": "Default" },
    "origin": "user",
    "routing": { "target_engine": "Prime", "priority": 5 },
    "model": { "name": "default_model", "context_window_tokens": 8192 },
    "output_routing": {
      "primary": { "destination": "web" },
      "source_destination": "web"
    }
  },
  "intent": { "user_intent": "chat", "system_task": "GenerateDraft" },
  "context": { "constraints": { "max_tokens": 2048, "time_budget_ms": 30000 } },
  "content": { "original_prompt": "Hello, GAIA.", "data_fields": [/*...*/] },
  "reasoning": {},
  "response": { "candidate": "", "confidence": 0.0 },
  "governance": { "safety": { "dry_run": true } },
  "metrics": { "token_usage": { "total_tokens": 0 } },
  "status": { "finalized": false, "state": "initialized" }
}
```

> **Canonical construction:** Use `gaia_common.utils.packet_factory.build_packet()`
> rather than hand-assembling packets. See `PacketSource` enum for source-specific defaults.

---

## 5 Task‑Instruction Registry

### 5.1 Schema

```jsonc
"TASK_INSTRUCTIONS": {
  "<key>": {
    "text": "First think step-by-step …", // ≤64 tokens
    "stage": "plan|refine|observe|act|verify",
    "max_tokens": 64,
    "last_updated": "YYYY-MM-DD"
  }
}
```

### 5.2 Initial Keys

| Key                    | Stage   | Purpose                                    |
| ---------------------- | ------- | ------------------------------------------ |
| initial\_planning      | Plan    | Generate step-by-step plan (PLAN:).        |
| refinement             | Refine  | Critique plan; append confidence.          |
| observer               | Observe | Monitor stream; emit INTERRUPT: if needed. |
| interruption\_handling | Act     | Repair after interrupt.                    |
| verification           | Verify  | Confirm success; emit VERIFY:.             |

---

## 6 Cognitive Stage Contracts

| Stage       | Inputs               | LLM must emit         | Failure Mode              | Instruction Key        |
| ----------- | -------------------- | --------------------- | ------------------------- | ---------------------- |
| **Plan**    | User prompt; history | PLAN: list            | Missing → retry/escalate  | initial\_planning      |
| **Refine**  | Previous PLAN        | PLAN + confidence=0.x | Low confidence → escalate | refinement             |
| **Observe** | Streaming RESPONSE   | INTERRUPT: reason     | ≥3 interrupts → high risk | observer               |
| **Act**     | Approved EXECUTE     | logs + RESPONSE: text | exec error → INTERRUPT:   | interruption\_handling |
| **Verify**  | Post-exec state      | VERIFY: summary       | fail → revert + alert     | verification           |

---

## 7 Output Routing Specification

The Output Router parses markers and dispatches each block to channels.

### 7.1 Content‑Type Markers

| Marker         | Regex prefix    | Purpose             | Nesting |
| -------------- | --------------- | ------------------- | ------- |
| PLAN:          | ^PLAN:          | Planned steps       | No      |
| EXECUTE:       | ^EXECUTE:       | Shell/primitives    | No      |
| RESPONSE:      | ^RESPONSE:      | User-visible text   | No      |
| THOUGHT\_SEED: | ^THOUGHT\_SEED: | Latent idea         | Yes     |
| INTERRUPT:     | ^INTERRUPT:     | Observer stop       | No      |
| VERIFY:        | ^VERIFY:        | Post-action summary | No      |

**Additional directives**:

```text
<<<POPULATE scratch.dataA WITH GAIADevMatrix.get_open_tasks()>>>
```

Fetches data into scratch slot.

```text
<<<SKETCH WRITE plan_v1:
1. Read dev_matrix
2. Identify completed tasks
3. Generate resolution script
>>>
```

Writes plan to sketchpad key plan\_v1.

```text
<<<SKETCH READ plan_v1 INTO scratch.dataB>>>
```

Loads sketchpad plan\_v1 into scratch.dataB.

### 7.2 Destination Matrix

| Marker → Channel | cli\_chat | web\_chat | discord\_chat | council\_chat | shell |
| ---------------- | --------- | --------- | ------------- | ------------- | ----- |
| PLAN             | ✓ log     | –         | –             | ✓             | –     |
| EXECUTE          | –         | –         | –             | –             | ✓     |
| RESPONSE         | ✓         | ✓         | ✓             | –             | –     |
| THOUGHT\_SEED    | –         | –         | –             | ✓             | –     |
| INTERRUPT        | ✓         | ✓         | ✓             | ✓             | –     |
| VERIFY           | ✓         | ✓         | ✓             | ✓             | –     |

### 7.3 Security & Redaction Philosophy

1. Identity & Persona embed guard-rails.
2. Observer monitors for violations.
3. Redaction only if earlier stages miss.

### 7.4 Example Flow

Refine emits PLAN → EXECUTE → RESPONSE, Router logs PLAN, runs shell, streams RESPONSE.

---

## 8 Council Protocol (GCP‑Core)

### 8.1 Message Envelope

```jsonc
{
  "msg_id":"b6a9f42e",
  "parent_id":null,
  "timestamp":"2025-07-11T19:22:00Z",
  "sender":"lite",
  "role":"observer",
  "type":"PROPOSAL|VOTE|INFO|ESCALATION|HEARTBEAT",
  "confidence":0.87,
  "risk_level":"low",
  "content":"<markdown or json>"
}
```

### 8.2 Message Types

| Type       | Purpose                          |
| ---------- | -------------------------------- |
| PROPOSAL   | Present plan or action           |
| VOTE       | `yes/no/abstain` on proposal\_id |
| INFO       | Non-binding info update          |
| ESCALATION | High-risk alert for Prime        |
| HEARTBEAT  | 30s keep-alive ping              |

### 8.3 Voting & Quorum

Quorum = any 2 distinct roles. Majority wins; tie → Prime.

### 8.4 Escalation Triggers

* risk\_level = high
* confidence <0.3
* 3 consecutive INTERRUPT events

### 8.5 Error & Timeout Handling

Missing heartbeat >90 s → role inactive, continue with quorum.

---

## 9 Versioning & Compatibility

Semantic Versioning: MAJOR.MINOR.PATCH

* **MAJOR** – breaking packet/stage changes
* **MINOR** – new optional fields
* **PATCH** – typos, clarifications

Backward window: N-1 MAJOR parsable; deprecate over two MINOR releases.

---

## 10 Reference Implementation Map

Updated 2026-12-21 for the service layout (the pre-SOA `app/` files are gone).

| Spec Section       | File(s)                                                                                       |
| ------------------ | --------------------------------------------------------------------------------------------- |
| Identity & Persona | `gaia-core/gaia_core/utils/prompt_builder.py` (identity facts), `knowledge/system_reference/core_identity.json`, `knowledge/personas/` |
| Packet Format      | `gaia-common/gaia_common/protocols/cognition_packet.py`, `contracts/schemas/cognition_packet.yaml` |
| Task Instructions  | `gaia-common/gaia_common/constants/gaia_constants.json` (`TASK_INSTRUCTIONS`)                  |
| Stage Contracts    | `gaia-core/gaia_core/cognition/agent_core.py`, `gaia-core/gaia_core/cognition/self_reflection.py` |
| Output Routing     | `gaia-core/gaia_core/utils/output_router.py` (parse, safety gate, dispatch), `gaia-core/gaia_core/utils/stream_observer.py` (observer interrupts) |
| Council Protocol   | Not running today; kept as a design for later, once the minds can disagree honestly rather than agree by reflex: `gcp_server.py` (planned), `council_manager.py` (planned). Notes between the minds today: `gaia-common/gaia_common/protocols/council_note.py`, `gaia-core/gaia_core/cognition/council_notes.py` |

---

## 11 Governance & Change Process

1. **Proposal** – open RFC PR using `/docs/RFC_template.md`.
2. **Review** – Azrael + Prime review; domain leads optional.
3. **Council Vote** – Prime, Lite, CodeMind cast votes; quorum ≥2.
4. **Merge** – On pass, PR merges; bump version per §9.
5. **Changelog** – `CHANGELOG.md` auto-updates via GitHub action.

---

*End of GAIA Cognition Protocol.*

---

## 12 Verification Summary (2025-07-19)

The current implementation of GAIA honors the Cognition Protocol as specified:

- Cognition packets are constructed with identity, persona, task-instruction, history, and user prompt, respecting token budgets and meta-header fields.
- All cognitive stages (Plan, Refine, Observe, Act, Verify) are implemented and mapped to code modules as described.
- Output routing, observer interrupts, and redaction are functional and validated in end-to-end tests.
- See `docs/gaia_core_blueprint.md` (removed) and `dev_log.md` (removed) for detailed verification and component status as of that date.

All major protocol requirements are met as of this date. Ongoing enhancements and governance will continue to ensure compliance.
