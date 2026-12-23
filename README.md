# pi-refine-compact

A [pi](https://github.com/earendil-works/pi) package that replaces the stock summarization (`/compact` and auto-compaction) with **chunked refine summarization** performed by a cheaper model of your choice.

Instead of one giant summarization call on the session model, the history is cut into chunks at turn boundaries and merged sequentially into a structured checkpoint using the *refine* summarizer ([arXiv 2308.15022](https://arxiv.org/abs/2308.15022)) — so the expensive summarization moves off the main model, and a small local model or a cheap cloud model can do the job.

**Note:** This extension does not affect the summarization used by `/tree`. Branch summarization solves a different problem and calls for a different approach.

## Install

```sh
pi install npm:pi-refine-compact
```

Requires pi **1.7.0 or newer** (`peerDependencies`): the settings list is built from `pi-tui`'s `SettingsList` and `ctx.ui.custom`, which older versions do not provide.

Alternative — install straight from the git source:

```sh
pi install git:github.com/Glashkoff/pi-refine-compact
```

## Use

1. Run `/compact-model` in pi. It opens a settings list: **Model** is the summarization mode (`off — pi's native compaction`, `session — follow the chat's model`, or a fixed `provider/id`, the same compact picker as `/model` with context sizes), **Thinking** is the summarizer's thinking level, opened as a list that holds `inherit` (the default — follow the session's current effective level, exactly as pi's stock compaction does), `none` (send no level at all and let the provider decide), every level the chosen model's definition declares besides `off`, and the stored level when that definition no longer lists it — each entry saying what it will send, with an omitted level marked `not declared`, and the budget rows show what is in effect and where each value comes from (`auto · 13.1k` versus an explicit number).
2. Work until it's time to compact — manually via `/compact`, or automatically at the context threshold.

That's it. `off` (the default) — or a disabled extension — leaves pi's stock behavior untouched; `session` runs the refine pipeline on whatever model the chat is using at compaction time.

## Notes

- The model's own context window, when known, drives chunking; unknown windows fall back to 32k.
- If the selected model disappears from the registry, a warning is shown and stock compaction proceeds for that session. `session` mode falls back to native the same way when the chat has no model (one info line, no nag), and warns when it is a virtual (router-only) entry, which cannot complete a request — the extension does no virtual routing.
- `~` marks estimates: chars are converted to tokens by a rough `charsPerToken` ratio (±10–20% for prose).
- The budget rows in the settings list are editable: Enter opens a one-line input, a number is stored as an explicit override, and an empty value or `auto` clears it back to the formula. Each row also prints where its current value comes from (`auto · 32k` = derived, a bare number = set explicitly, `3 (default)` = built in). Token budgets take integers ≥ 0; `charsPerToken` takes a number ≥ 1.
- Extensions run with full system access — review the source before installing (it's one file: `extensions/pi-refine-compact.ts`; the only network calls it makes are the summarizer LLM requests you configure).
- Images are summarized as compact `[image: <mime>, <size>, <path or tool>]` references, never as base64: pi's serializer sends no image bytes to the summarizer, so counting the payload made every image-bearing turn look oversized and become its own chunk. The original messages and kept tail retain the real images. Thinking blocks are not counted either — pi's serializer drops them too.

## Settings

File: `$PI_CODING_AGENT_DIR/pi-refine-compact-settings.json` (i.e. `~/.pi/agent/pi-refine-compact-settings.json` by default).

Every field is optional. An omitted field means **auto** — a formula derived from the chosen summarizer's context window and pi's `compaction.reserveTokens` setting. An invalid value is reported in the UI and ignored (the auto formula applies); nothing fails silently.

| Key | Type | Auto (default) | Meaning |
|---|---|---|---|
| `model` | `string` \| `null` | `null` — native (pi's stock compaction) | Summarizer as `provider/id`, `"session"` for the chat's current model, or `null` for native compaction; also set by `/compact-model` |
| `maxPromptTokens` | int ≥ 0 | `min(32000, 0.5 × summarizer ctx)` | Hard cap on one summarizer request; a larger chunk is split preemptively |
| `maxOutputTokens` | int ≥ 0 | `min(max(2048, 0.8 × reserveTokens) + thinking room, sumCtx − maxPromptTokens − ~1000, model.maxTokens)` | `maxTokens` for summarizer calls: the visible budget plus the thinking room, clamped by the free headroom and the model's own limit. An explicit setting is used as-is — no thinking room is added on top, and a warning says so when a level is set |
| `thinkingHeadroom` | object: level → int ≥ 0 | per level: `minimal 1024`, `low 2048`, `medium 8192`, `high 16384`, `xhigh`/`max` 32768; `8192` when no level is sent (`none`, or a session that runs no level) | Reserve kept for thinking inside the reply cap, **per level**: `{"high": 20000, "inherit": 8192}`. An absent key means the built-in estimate for that level; the `inherit` slot is used whenever nothing is sent. Thinking shares `maxTokens` with the visible summary, so this is what keeps the reply from being starved. No floor is applied: `0` is a valid choice |
| `summaryCeilingTokens` | int ≥ 0 | `min(0.35 × summarizer ctx, 0.5 × maxPromptTokens, 0.6 × visible reply)` | When the accumulated summary exceeds this, the checkpoint itself is compressed. Measured against what the model can actually write — the thinking room inside `maxTokens` produces no summary text, so it is not counted. An explicit value is used as-is; when it is above what one reply can carry (60% of the visible reply), a warning names both numbers |
| `charsPerToken` | number ≥ 1 | `3` | Chars-per-token estimate for your typical conversation language (see below) |
| `reasoning` | thinking level \| `"inherit"` \| `"none"` | `"inherit"` | Thinking level for summarizer calls (it shares the reply cap with the visible summary). `"inherit"` sends the session's current effective thinking level — exactly what pi's stock compaction does. `"none"` sends no level at all, so the provider's own default applies (the behaviour of 0.2.1); `null` and `"off"` are its old spellings and normalize to it. A fixed level that the summarizer's model definition does not declare is replaced by the nearest declared level — or the first declared one for a name pi does not know — and the substitution is announced when the model is picked and at each compaction. The menu marks such a level `not declared`. |


The thinking reserve is kept **per level**, because thinking shares the reply cap with the summary and different levels spend very different amounts of it. The row in `/compact-model` is titled with the level it edits — `Thinking room (high)`, `Thinking room (medium)` when the level comes from the session, or `Thinking room (no level)` when nothing is sent — and editing it changes only that level's value. With `inherit` the reserve follows the session's level, because that is the level pi sends; with `none`, or a session running no level, the `inherit` slot of the map is used.

The row edits the entry of the level in its title — the selected one — so a number typed while that level is not declared applies once that level is sent, not to the level the run uses meanwhile. The reserve that **compaction applies** is the one of the level actually sent: if the chosen model's definition does not declare the stored level, compaction asks pi for the nearest declared level and uses that level's number, not the number tuned for the level the model cannot send. The row's description names that reserve while the mismatch lasts. The substitution is also announced — once when the model is picked, and once per compaction run — and the stored level stays in the file, so switching back needs no re-selection.

Levels this build has never heard of are accepted: the list of level names belongs to pi and the provider, so the file is checked for shape rather than against a fixed list. An unknown level without a reserve of its own uses the `8192` base and warns about it. A single number (`"thinkingHeadroom": 8192`) is the older shape: it is bound to the level stored in `reasoning` on read, and ignored with a warning when no level is stored.

The auto prompt cap is `min(32000, 0.5 × summarizer ctx)` — e.g. 16000 tokens on the 32k fallback window, 32000 for any summarizer with ≥ 64k context. It scales down for smaller summarizers so the cap always leaves room for instructions, the previous summary, and the reply. If you want large summarizers to receive larger chunks, set `maxPromptTokens` explicitly.

### `charsPerToken`

Chunk sizes are estimated from character counts. The default `3` is tuned for Cyrillic prose mixed with JSON/tool-call wrappers (~2.4 real chars/token). Rough guidance:

| Typical conversation | `charsPerToken` |
|---|---|
| Cyrillic + code | `3` (default) |
| Mostly English prose + code | `4` |
| CJK text | `1.5`–`2` |

### Example

```json
{
  "model": "llamacpp/Ling-3.0-tiny",
  "maxPromptTokens": 16000,
  "charsPerToken": 4
}
```

## Details

### How it works

**Chunked refine** — the compacted prefix is cut into chunks at turn boundaries and merged sequentially by a cheaper summarizer into a structured checkpoint.
**Cheap and long** — the compression runs on a small local or cloud model, so the main model doesn't pay for it and long histories fit on a modest context window.
**Resilient** — chunks re-split on output limits, computed chunks are cached per session/summarizer/budgets, and a failing intermediate compression degrades instead of aborting.

See [DESIGN.md](docs/DESIGN.md) for the full algorithm — budget derivation, chunking, the refine loop, resilience, and the char-based sizing rationale.
See [CHANGELOG.md](CHANGELOG.md) for notable changes per version.

### What a compaction reports

Every `/compact` (and every auto-compaction) writes one entry whose token usage can be read two ways:

- `usage` — every summarizer call the run made. This is what pi's own accounting adds to the session.
- `details.usageAccepted` / `details.usageDiscarded` — the same total split by outcome. **Accepted** means the reply's text became the new running summary. **Discarded** means tokens were paid for and the text was thrown away: a reply cut off at the output limit (including one that was never retried), a provider error or abort, an empty reply.

`usageAccepted + usageDiscarded` equals `usage` by construction, so `usageDiscarded` is the retry bill: it is the first number to look at when a compaction felt expensive. A reply served from the chunk cache costs nothing and appears in neither figure. A cancelled run throws instead of writing an entry, so an interrupted compaction records nothing at all.

### Trade-offs and limitations

This approach trades off latency, precision, and token efficiency for cheaper main-model usage and long-history compression on small/cheap summarizers. It works best when the summarizer is significantly less expensive than the main model.

**Strengths:**

- **Cheaper main-model usage** — the compression step runs on the chosen summarizer (often a small, cheap or local model) instead of the main model, so you don't burn expensive context on a pure housekeeping task.
- **Very long histories on a small window** — chunking plus the recursive
- **Structured, downstream-friendly checkpoint** — the fixed format is easy for another LLM to consume and preserves file paths, commands, and decisions verbatim.
- **Resilient by design** — preemptive and length-cap splits, pi-style retries (up to 3 with exponential backoff) on transient failures, in-memory reuse of computed chunks, and degraded mode for checkpoint compression mean compaction almost never aborts outright.
- **Multi-stage aware** — it seeds from `previousSummary`, so repeated compactions build on the prior checkpoint instead of starting over.

**Weaknesses:**

- **Many calls, more latency** — one summarize call per chunk (plus splits and occasional checkpoint compression) instead of a single stock compaction call. On a cheap model the per-token cost is lower, but wall-clock latency and the number of round-trips are higher.
- **Redundant re-processing** — the accumulated summary is re-sent with every chunk, so the summarizer reprocesses the same content repeatedly. That extra token cost is the price of fitting a large history into a small window.
- **Cumulative information loss** — each refine step compresses already-compressed memory (lossy compression of lossy data). Over many chunks and repeated compactions the checkpoint slowly drifts; fine-grained details are lost first (the recursive method's well-known weakness, not a bug in this implementation).
- **Bounded by the summarizer's quality** — the checkpoint is only as good as the summarizer running it; a weak summarizer yields a weak checkpoint regardless of how good the main model is.
- **Imprecise size estimation** — the char-based `charsPerToken` estimate (`approxTokensOfChars = ceil(chars / charsPerToken)`) can be off, causing occasional over- or under-sizing of chunks; the splitters handle this at extra cost (see `charsPerToken`).
- **Interdependent budget constants** — the whole budget chain is tuned as a unit (see DESIGN.md); tuning one knob in isolation tends to break it.
- **Additional model dependency** — the extension needs a second model configured; if it is slow, unavailable, or misconfigured, compaction degrades or falls back to stock (which loses the benefit).

## Compatibility

Built and type-checked against `@earendil-works/pi-coding-agent` **1.7.0**, the minimum this package declares in `peerDependencies`. The `session_before_compact` hook, the `modelRegistry` API and the TUI components this extension builds on (`SettingsList`, `ctx.ui.custom`) are pi's extension surface and may change in minor releases; pin the install ref if stability matters.

## License

[MIT](LICENSE)
