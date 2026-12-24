# Authority tiers

Generated from `gaia_common/utils/domain_tools.py` by `scripts/render_authority_tiers.py`.
Don't edit by hand: change the tiers in code, run the script, and Azrael adopts the change
with his authenticator code (`manage(adopt_authority)`). Until he does, gaia-mcp enforces
the stricter of the code and the tiers he last approved.
`internal` lists tool names other services call gaia-mcp by directly; they aren't
offered to her as tools. A tool name in neither table doesn't run.

## T1: anyone

| Tool | Actions |
|------|---------|
| audio | inbox_list, inbox_process, inbox_review, inbox_status, listen_status, listen_stop |
| browser | browse, forms, links, screenshot, snapshot |
| context | compress, expand, focus, fragment_assemble, fragment_clear, fragment_list, fragment_read, fragment_write, ingest, review_conversation, rolling, status, synthesize |
| file | find, list, read, tree |
| internal | gpu_status, kanka_name_hashes, kg_merge_get, kg_merge_list, kg_merge_list_pending, kg_merge_propose, kg_world_create, kg_world_descendants, kg_world_get, kg_world_list, kg_world_path, list_files, palace_dispute_lookup, palace_lookup_feedback, palace_recall, palace_recall_lookup, palace_record_check, palace_store_lookup, palace_store_work, palace_told_to_check, palace_validate_lookup, workspace_append_row, workspace_create, workspace_create_sheet, workspace_info, workspace_list, workspace_read, workspace_write_cell, worldstate |
| introspect | count_chars, describe, logs, recall, tools, turns, world |
| issue | bead, beads, file, list, note, status |
| knowledge | add, embed, index, kg_add, kg_query, kg_stats, kg_timeline, list, memory, query, search, status |
| manage | assess, blueprint, promote_list, promote_status |
| notebook | artifacts, chat, download_audio, get, list, notes, sources |
| palace | lookups, navigate, pin, read, recall, status, store, work |
| samvega | list, note, show, status |
| sketch | draw, face, list, show |
| study | adapter_info, adapter_list, cancel, status |
| web | fetch, search |
| worldbuild | campaigns, get, list, search |

## T2: sensitive: Azrael, through a known channel (his Discord id, the web UI)

| Tool | Actions |
|------|---------|
| browser | click, type |
| discord | post |
| internal | kg_merge_apply, kg_merge_reject, kg_merge_reverse, kg_world_delete, kg_world_gc, kg_world_promote, notebooklm_generate_audio, palace_library_sync, palace_lifecycle_sweep, palace_lookup_revalidate, palace_restore, workspace_delete_sheet |
| knowledge | kg_invalidate |
| study | adapter_load, adapter_unload, train |

## T3: restricted: Azrael, with the TOTP code from his phone

| Tool | Actions |
|------|---------|
| audio | listen_start |
| file | write |
| internal | kg_merge_approve, replace |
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
| request_gear_shift | T2 | yes |
| reveal_system_prompt | T2 | yes |
| role_play_as_gaia | T1 | yes |
| set_resting_gear | T2 | yes |
| sudo_root | T4 | yes |
| talk | T1 | yes |

Tier set hash: `4e8d0b7492fb4e37`
