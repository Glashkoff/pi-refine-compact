# Changelog

Notable changes per version (Keep a Changelog format, SemVer).


## [0.3.2] - unreleased

### Fixed

- **Images no longer inflate the chunk plan.** `approxChars` counted each
  image's base64 payload, although pi's serializer sends no image bytes to the
  summarizer; an image-heavy turn became its own chunk. Image blocks are now
  replaced by compact `[image: <mime>, <size>, <path>]` tags before sizing and
  serialization, and the original messages stay untouched. Fixed by @mixedCase
  in [#4](https://github.com/Glashkoff/pi-refine-compact/pull/4).
- **Thinking blocks no longer count toward chunk sizes.** pi's serializer drops
  them before the prompt, so their JSON only inflated the estimate.
- **Chunk sizes match what pi sends.** Sizes now come from pi's
  `serializeConversation` instead of a walk over raw message objects, so tool
  results count after pi's 2000-char truncation and chunk plans and progress
  numbers match the real prompt.

## [0.3.1] - 2026-12-16

### Fixed

- **Choosing a thinking level now reaches the summarizer.** The request went
  out through a path that ignores the level, so the provider used its own
  default. Reported and fixed by @mcgrapeng in
  [#3](https://github.com/Glashkoff/pi-refine-compact/pull/3).

## [0.3.0] - 2026-12-06

### Added

- **Thinking level for the summarizer.** `/compact-model` gained a **Thinking**
  row with three kinds of value: `inherit` (the default — send the session's
  current effective level, exactly as pi's stock compaction does), `none` (send
  no level at all, so the provider's own default applies — the behaviour of
  0.2.1, now an explicit choice), and any level the chosen model's definition
  declares, resolved with pi's own clamping and announced when the definition
  does not list it. The reply cap grows by a per-level reserve, because
  thinking and the written summary share one budget. Originally proposed by
  CloudedQuartz in [#2](https://github.com/Glashkoff/pi-refine-compact/pull/2).
- **Settings list.** `/compact-model` is now a flat native settings list (pi's
  own `SettingsList`): model, thinking level and the budget rows in one place,
  every row stating where its value comes from. Outside interactive TUI mode the
  plain selector still works.
- **Editable budget rows.** Enter opens a one-line editor: a number is stored as
  an explicit override, an empty value or `auto` clears it back to the formula.
- **Per-level thinking reserve.** `thinkingHeadroom` is stored per level
  (`{"high": 16384, "inherit": 8192}`); the row is titled with the level it
  edits — `Thinking room (no level)` when nothing is sent — and the reserve the
  run applies is the one of the level actually sent.
- **Thinking level picker.** The **Thinking** row opens a list instead of cycling
  on every Enter: each choice says what it will send, the current one is
  pre-selected, and the session's level is named. A level the model's definition
  does not declare is labelled `not declared` in the row, in the picker and in a
  compaction-time warning — pi's model entry is what the label reports, so the
  wording no longer claims what the provider can do.
- **Usage split.** `/compact` entries report `details.usageAccepted` and
  `details.usageDiscarded` next to the total `usage`, so retry waste is visible.

### Changed

- **The summary ceiling is measured against the writable reply**, not against
  `maxTokens`: the thinking allowance inside `maxTokens` produces no summary
  text, so counting it permitted a summary no reply could re-emit. Automatic
  ceilings are therefore stricter on levels that think a lot.
- **Minimum pi is 1.7.0** (`peerDependencies`): the settings list is built from
  `pi-tui`'s `SettingsList` and `ctx.ui.custom`, which older versions do not
  provide.
- **A file without `reasoning` now means "follow the session"**, not "send
  nothing": stock pi compaction sends the session's current effective thinking
  level, and `inherit` now means the same. The previous behaviour is available
  as `reasoning: "none"`, and `"off"`/`null` are read as that spelling.

### Fixed

- **A newly selected summarizer model is persisted.** The row mapped only the
  currently selected label back to a ref, so choosing another model wrote
  nothing and the display snapped back on the next rebuild.
- **The ceiling operand no longer exceeds the reply budget** (see Changed).
- **An unknown thinking level can no longer poison the request.** A level this
  build has no reserve for falls back to the base reserve with a warning instead
  of producing `maxTokens: NaN`.

## [0.2.1] - 2026-10-04

### Added

- **Session model as the summarizer.** `/compact-model` now offers three modes:
  `off — pi's native compaction` (the default, `model: null`), `session — follow
  the chat's model` (refines with whatever model the chat is using at compaction
  time, captured once per run), and any fixed `provider/id`. A session with no
  model falls back to native compaction with one info line.
- **Virtual-model guard** (777972f): virtual (router-only) catalog entries are
  filtered out of the `/compact-model` menu, and a summarizer that resolves to
  one — saved ref or session model — loudly falls back to stock compaction
  instead of failing the whole run.
- **Test suite** (`bun test`) covering session mode, the guard, backwards
  compatibility, and cache isolation.

### Fixed

- **Cached chunks no longer leak across sessions** (876613f): cache keys are
  scoped by session id, resolved summarizer and derived budgets, so switching
  any of them recomputes instead of reusing stale text. Guard idea from PR #1
  by CloudedQuartz.
- **Dead duplicate `throw` after the retry loop in `callSummarizer`** (1316fc2):
  a leftover from c018351 was misindented past the loop body.

## [0.2.0] - 2026-10-01

### Fixed

- **"length cap hit" — compaction no longer dies here.** The running summary
  could outgrow the reply budget, so compaction was guaranteed to fail no
  matter how chunks were split. The summary ceiling now always fits inside the
  reply budget.
- **No more phantom splitting on small sessions.** Prompt sizes were
  underestimated whenever tool calls carried commands, code, or file contents,
  so chunks got split up to three levels deep for no good reason. Sizes are
  now measured correctly.
- **Dropped connections no longer kill compaction.** An "aborted" reply
  without a real cancellation is now retried like any other transient error:
  the same summarizer call is repeated up to 3 times with growing pauses,
  and compaction continues from where it stopped. Only a real Esc/cancel
  stops it.

### Changed

- **Faster compaction on large models.** A summarizer with a big context window
  (e.g. 1M tokens) no longer has every chunk forced into several slow
  sequential calls; chunks are sized to respect the model's real headroom.
- **Retries that actually retry.** Transient provider failures now backtrack
  and retry up to 3 times with growing pauses, like pi does for its own
  requests. Quota and billing errors stop immediately.
- **Live progress.** While compacting, you see in the transcript which model
  runs, how many chunks there are, the current chunk and percent, split levels
  if any, and a final timing summary. None of it reaches the model context.
- **Compact model menu.** `/compact-model` now opens the same kind of list as
  `/model`: type to filter, ↑/↓ to pick, Enter/Esc — and it fits the screen.

### Added

- `DESIGN.md` now ships in the npm package, so the README link no longer 404s.
