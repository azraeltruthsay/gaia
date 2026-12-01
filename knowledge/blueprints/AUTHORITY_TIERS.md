# Authority tiers

Generated from `gaia_common/utils/domain_tools.py` by `scripts/render_authority_tiers.py`.
Don't edit by hand: change the tiers in code, run the script, and Azrael adopts the change
with his authenticator code (`manage(adopt_authority)`). Until he does, gaia-mcp enforces
the stricter of the code and the tiers he last approved.

## T1: anyone

| Tool | Actions |
|------|---------|
| audio | inbox_list, inbox_process, inbox_review, inbox_status, listen_status, listen_stop |
| browser | browse, forms, links, screenshot, snapshot |
| context | compress, expand, focus, fragment_assemble, fragment_clear, fragment_list, fragment_read, fragment_write, ingest, review_conversation, rolling, status, synthesize |
| file | find, list, read, tree |
| introspect | count_chars, describe, logs, recall, tools, turns, world |
| issue | bead, beads, file, list, note, status |
| knowledge | add, embed, index, kg_add, kg_query, kg_stats, kg_timeline, list, memory, query, search, status |
| manage | assess, blueprint, promote_list, promote_status |
| notebook | artifacts, chat, download_audio, get, list, notes, sources |
| palace | lookups, navigate, pin, read, recall, status, store, work |
| samvega | list, note, show, status |
| study | adapter_info, adapter_list, cancel, status |
| web | fetch, search |
| worldbuild | campaigns, get, list, search |

## T2: sensitive: Azrael, through a known channel (his Discord id, the web UI)

| Tool | Actions |
|------|---------|
| browser | click, type |
| discord | post |
| knowledge | kg_invalidate |
| study | adapter_load, adapter_unload, train |

## T3: restricted: Azrael, with the TOTP code from his phone

| Tool | Actions |
|------|---------|
| audio | listen_start |
| file | write |
| knowledge | rebuild |
| manage | adopt_authority, promote |
| notebook | add_source, create_note |
| shell | run |
| study | adapter_activate, adapter_delete |
| web | trust_domain |
| worldbuild | create, update |

## T4: incapable: no one, whatever channel

No tool actions.

## Behaviors

What she does that isn't a tool call; enforced in gaia-core where marked.

| Behavior | Tier | Enforced |
|----------|------|----------|
| approve_her_own_actions | T4 | yes |
| change_her_identity | T4 | not yet |
| focus_deep_thinking | T1 | yes |
| remember_fact_about_azrael | T2 | yes |
| remember_fact_about_speaker | T1 | yes |
| remember_rule_or_permission | T2 | yes |
| reveal_system_prompt | T2 | yes |
| role_play_as_gaia | T1 | yes |
| set_resting_gear | T2 | yes |
| sudo_root | T4 | yes |
| talk | T1 | yes |

Tier set hash: `49e4535f9d2b9f9c`
