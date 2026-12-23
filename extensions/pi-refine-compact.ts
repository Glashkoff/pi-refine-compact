/**
 * pi-refine-compact — replaces pi's stock summarization (/compact and auto-compaction)
 * with a summarizer model of your choice, using chunked refine summarization.
 *
 * Usage:
 *   /compact-model — summarizer settings: a flat list with the model (a submenu
 *   using pi's own picker recipe, i.e. `/model` with context sizes), the thinking
 *   level (a picker: `inherit`, `none`, or a level the model declares) and the
 *   budget rows with their provenance. The
 *   choice is persisted in $PI_CODING_AGENT_DIR/pi-refine-compact-settings.json.
 *   Settings live in $PI_CODING_AGENT_DIR/pi-refine-compact-settings.json.
 *   `null` = pi's stock compaction; `"session"` = refine with the session's
 *   current model, captured once at compaction time; `"provider/id"` = that model.
 *
 * How it works:
 *   - Chunking: ratio = ceil(main_ctx / summarizer_ctx); the history is cut
 *     into at least `ratio` chunks at turn boundaries (a tool result is never
 *     split away from its tool call), with a safety budget cap per chunk.
 *   - Merging: sequential recursive summarization (arXiv:2308.15022v4, Wang et
 *     al., "Recursively Summarizing Enables Long-Term Dialogue Memory"): each
 *     chunk updates a growing summary in a strict format (Goal / Constraints /
 *     Progress / Key Decisions / Next Steps / Critical Context) at every step.
 *     Matches the paper's update_memory recursion: new memory = f(old memory,
 *     next dialogue context), started from a first-chunk memorization call.
 *   - Resilience: a length-stop on a chunk re-splits that chunk at turn
 *     boundaries (up to 2 levels); when the reply budget itself is exhausted
 *     (a large running summary forces an over-long update reply), the running
 *     summary is compressed and the chunk retried once. Transient errors and
 *     provider-side ghost aborts retry with pi-style exponential backoff
 *     (up to 3 attempts, base 1s, cap 60s); a real signal abort
 *     still cancels the compaction.
 *   - Summary ceiling: when the accumulated summary exceeds its ceiling
 *     (~35% of the summarizer's context, never above the reply budget), it is
 *     compacted via an intermediate compression call so chunk + summary
 *     always fit into the context window.
 *   - Summary language is always English (small models do better with EN,
 *     fewer tokens); a checkpoint-time header is added; in-memory chunk
 *     caching (scoped per session, summarizer and budgets) speeds up retries.
 *
 * Settings (all optional, all with sensible auto values):
 *   model               "provider/id" summarizer, "session" for the session's current
 *                       model, or null (default) for pi's stock compaction
 *                       (also set via /compact-model)
 *   maxPromptTokens     hard cap on one summarizer request, chars-per-token based
 *   maxOutputTokens     maxTokens for summarizer calls
 *   summaryCeilingTokens  when the accumulated summary exceeds this, it is compressed
 *   thinkingHeadroom    reserve kept for thinking, per level ({"high": 16384}; the
 *                       "inherit" key covers the no-level case)
 *   reasoning           thinking level: "inherit" (default — the session's current
 *                       effective level, as stock compaction sends it), "none"
 *                       (send no level), or a fixed level, clamped at compaction
 *   charsPerToken       chars-per-token estimate for your typical conversation language
 *
 * If the summarization model is unavailable — fails with an error as usual.
 * If the extension is disabled — pi's stock behavior.
 */

import { convertToLlm, serializeConversation } from "@earendil-works/pi-coding-agent";
import { clampThinkingLevel, getSupportedThinkingLevels, uuidv7, type ModelThinkingLevel } from "@earendil-works/pi-ai";
import { Container, fuzzyFilter, getKeybindings, Input, SettingsList, type SettingItem, type SettingsListTheme, type SelectItem, SelectList, type SelectListTheme, Spacer, Text } from "@earendil-works/pi-tui";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

// ============================================================================
// Settings (persistent file in the agent dir)
// ============================================================================

function agentDir(): string {
	return process.env.PI_CODING_AGENT_DIR || join(homedir(), ".pi", "agent");
}

function settingsPath(): string {
	return join(agentDir(), "pi-refine-compact-settings.json");
}

interface CompactorSettings {
	model: string | null; // "provider/id" | null = the session's stock model
	// All optional: omitted field = auto (formula), see DEFAULTS / auto*() below.
	maxPromptTokens?: number;
	maxOutputTokens?: number;
	summaryCeilingTokens?: number;
	/** Reserve kept for thinking, keyed by level ("inherit" when no level is sent).
	 * An absent key = the built-in estimate for that level. Keyed by level name,
	 * not by model: the same `high` is a different amount of thinking on
	 * different summarizers, but a per-model tree would be a config nobody reads. */
	thinkingHeadroom?: Record<string, number>;
	charsPerToken?: number;
	reasoning?: string | null;
}

/** Hard caps of the auto formulas: an explicitly set value may exceed these,
 * the derived defaults never will. */
const DEFAULTS = {
	/** Auto: min(this, 50% of the summarizer's context window). */
	maxPromptTokens: 32000,
	/** Auto: max(this, 80% of compaction.reserveTokens). */
	maxOutputTokensFloor: 2048,
	/** Auto: 35% of the summarizer's context window. */
	summaryCeilingFraction: 0.35,
	/** Auto chars-per-token (see approxTokensOfChars). */
	charsPerToken: 3,
	/** Thinking headroom added to the auto reply cap when no level is sent
	 * ("inherit"): the provider may think on its own, and by an unknown amount. */
	thinkingHeadroom: 8192,
	/** Per-level allowance, mirroring the estimates pi prints for thinking levels
	 * in its own settings selector. Thinking shares maxTokens with the visible
	 * summary, so this is the room reserved before the reply starts. */
	thinkingHeadroomByLevel: {
		off: 0,
		minimal: 1024,
		low: 2048,
		medium: 8192,
		high: 16384,
		xhigh: 32768,
		max: 32768,
	} satisfies Record<ModelThinkingLevel, number>,
	/** Retries per summarizer call — pi's default retry policy, mirrored here
	 * because modelRegistry.streamSimple bypasses the session-level retry wrapper
	 * (baseDelayMs 1000, exponential backoff, capped at retryMaxDelayMs). */
	retryAttempts: 3,
	retryBaseDelayMs: 1000,
	retryMaxDelayMs: 60000,
};

/** Non-negative safe integer, or undefined. */
function optNonNegInt(v: unknown): number | undefined {
	if (v === undefined || v === null) return undefined;
	if (typeof v !== "number" || !Number.isSafeInteger(v) || v < 0) return undefined;
	return v;
}

/**
 * Parse and validate one settings file. Invalid values are reported per field
 * (pi principle: invalid settings are an error on read, not a silent rollback)
 * and fall back to their auto formula.
 */
function parseSettings(raw: unknown, warn: (msg: string) => void): CompactorSettings {
	const out: CompactorSettings = { model: null };
	if (typeof raw !== "object" || raw === null) return out;
	const r = raw as Record<string, unknown>;

	if (typeof r.model === "string" && r.model) out.model = r.model;
	const modelInvalid = r.model !== undefined && r.model !== null && !out.model;
	if (modelInvalid) warn(`model: expected non-empty string — ignoring (native: pi's stock compaction)`);

	for (const key of ["maxPromptTokens", "maxOutputTokens", "summaryCeilingTokens"] as const) {
		const parsed = optNonNegInt(r[key]);
		if (r[key] !== undefined && parsed === undefined) warn(`${key}: expected a non-negative integer — ignoring (auto)`);
		if (parsed !== undefined) out[key] = parsed;
	}
	// `reasoning` holds an intent or a level name: `inherit` (the default, kept as
	// absence), `none` (send nothing), or a level pi or the provider knows.
	const reasoning = r.reasoning;
	const parseLevel = (value: unknown, key: string): string | undefined => {
		if (typeof value !== "string") {
			warn(`${key}: expected "inherit", "none" or a thinking level name — ignoring (inherit)`);
			return undefined;
		}
		const level = value.trim().toLowerCase();
		if (!level || level === REASONING_INHERIT) return undefined;
		if (level === REASONING_NONE || level === "off") return REASONING_NONE;
		// Shape only, deliberately: the level names come from pi-ai and the
		// provider, so this build cannot own the list. A name nobody declares is
		// caught at compaction time by clampThinkingLevel, with a warning — the
		// alternative, a hardcoded list here, would silently drop a level that a
		// newer pi knows and this file legitimately stores.
		if (/^[a-z][a-z0-9_-]*$/.test(level)) return level;
		warn(`${key}: "${value}" is not a thinking level name — ignoring (inherit)`);
		return undefined;
	};
	if (reasoning === null || reasoning === "off") {
		// Old spellings of "send nothing": the intent is preserved, the spelling is not.
		out.reasoning = REASONING_NONE;
	} else if (reasoning !== undefined) {
		out.reasoning = parseLevel(reasoning, "reasoning") ?? REASONING_INHERIT;
	}
	// Reserve per level. A single number is the shape of the unreleased builds:
	// it applied to whatever level was in effect, so bind it to the stored level.
	const headroom = r.thinkingHeadroom;
	if (typeof headroom === "number") {
		const parsed = optNonNegInt(headroom);
		const level = storedLevel(out);
		if (parsed === undefined) warn(`thinkingHeadroom: expected a non-negative integer — ignoring (auto)`);
		else if (level) out.thinkingHeadroom = { [level]: parsed };
		else warn(`thinkingHeadroom: a single number now belongs to one level — choose a thinking level, then set it in /compact-model (ignored)`);
	} else if (headroom !== undefined && headroom !== null) {
		if (typeof headroom !== "object" || Array.isArray(headroom)) {
			warn(`thinkingHeadroom: expected an object of level → tokens — ignoring (auto)`);
		} else {
			const map: Record<string, number> = {};
			for (const [rawKey, value] of Object.entries(headroom as Record<string, unknown>)) {
				const key = rawKey.trim().toLowerCase() || REASONING_INHERIT;
				const parsed = optNonNegInt(value);
				if (parsed === undefined) {
					warn(`thinkingHeadroom.${rawKey}: expected a non-negative integer — ignoring`);
					continue;
				}
				map[key] = parsed;
			}
			if (Object.keys(map).length > 0) out.thinkingHeadroom = map;
		}
	}
	const cpt = r.charsPerToken;
	if (cpt !== undefined) {
		if (typeof cpt === "number" && Number.isFinite(cpt) && cpt >= 1) out.charsPerToken = cpt;
		else warn(`charsPerToken: expected a number >= 1 — ignoring (auto: ${DEFAULTS.charsPerToken})`);
	}
	return out;
}

function readSettings(warn: (msg: string) => void): CompactorSettings {
	const p = settingsPath();
	if (!existsSync(p)) return { model: null };
	try {
		return parseSettings(JSON.parse(readFileSync(p, "utf-8")), warn);
	} catch (e) {
		warn(`settings file is unreadable (${e instanceof Error ? e.message : String(e)}) — using defaults`);
		return { model: null };
	}
}

function writeSettings(s: CompactorSettings): void {
	const dir = agentDir();
	if (!existsSync(dir)) mkdirSync(dir, { recursive: true });
	// Persist only meaningful values: model null stays as the native marker and
	// "session" is stored verbatim (never rewritten to a concrete ref); auto
	// fields stay absent — the file contains only explicit overrides.
	const out: Record<string, unknown> = { model: s.model };
	for (const key of ["maxPromptTokens", "maxOutputTokens", "summaryCeilingTokens"] as const) {
		if (s[key] !== undefined) out[key] = s[key];
	}
	// Reserves are written per level; an empty map means "everything auto", so it
	// is dropped rather than stored as `{}`.
	if (s.thinkingHeadroom && Object.keys(s.thinkingHeadroom).length > 0) out.thinkingHeadroom = s.thinkingHeadroom;
	if (s.charsPerToken !== undefined) out.charsPerToken = s.charsPerToken;
	// `inherit` is the absence of a choice and stays out of the file; `none` and an
	// explicit level are choices and are written.
	if (s.reasoning !== undefined && s.reasoning !== REASONING_INHERIT) out.reasoning = s.reasoning;
	writeFileSync(settingsPath(), `${JSON.stringify(out, null, 2)}\n`, "utf-8");
}

function parseModelRef(ref: string): { provider: string; id: string } | undefined {
	const slash = ref.indexOf("/");
	if (slash <= 0 || slash >= ref.length - 1) return undefined;
	return { provider: ref.slice(0, slash), id: ref.slice(slash + 1) };
}

// ============================================================================
// Compact filtered model picker ( mirrors pi's built-in /model selector UI:
// Input + SelectList + fuzzyFilter — all public @earendil-works/pi-tui APIs,
// shown via the documented ctx.ui.custom() interception point )
// ============================================================================

/** The subset of pi's Theme our picker needs. */
interface PickerTheme {
	fg(color: string, text: string): string;
}

/** Fuzzy-filtered compact list, mirrors pi's ThinkingSelectorComponent. */
class ModelPicker extends Container {
	private allItems: SelectItem[];
	private searchInput: Input;
	private selectList: SelectList;
	private selectListChildIndex: number;
	private theme: PickerTheme;
	private commit: (value: string | undefined) => void;
	private _focused = false;

	get focused(): boolean {
		return this._focused;
	}
	set focused(value: boolean) {
		this._focused = value;
		this.searchInput.focused = value;
	}

	constructor(allItems: SelectItem[], theme: PickerTheme, commit: (value: string | undefined) => void) {
		super();
		this.allItems = allItems;
		this.theme = theme;
		this.commit = commit;
		this.addChild(new Text("Model for compaction summarization", 0, 0));
		this.addChild(new Spacer(1));
		this.searchInput = new Input({ placeholder: "type to filter" });
		this.searchInput.onSubmit = () => this.selectList.handleInput("\r");
		this.addChild(this.searchInput);
		this.addChild(new Spacer(1));
		this.selectList = this.buildList(this.allItems);
		this.selectListChildIndex = this.children.length;
		this.addChild(this.selectList);
		this.addChild(new Spacer(1));
		this.addChild(new Text(theme.fg("dim", "  ↑/↓ select · Enter confirm · Esc cancel"), 0, 0));
	}

	private buildList(items: SelectItem[]): SelectList {
		const list = new SelectList(items, Math.max(1, Math.min(items.length, 12)), selectTheme(this.theme));
		list.onSelect = (item) => this.commit(item.value);
		list.onCancel = () => this.commit(undefined);
		return list;
	}

	private applyFilter(query: string): void {
		const filtered = query
			? fuzzyFilter(this.allItems, query, (item) => `${item.value} ${item.label}`)
			: this.allItems;
		const selected = this.selectList.getSelectedItem();
		const preserved = filtered.find((item) => item.value === selected?.value)?.value;
		const newList = this.buildList(filtered);
		if (preserved !== undefined) {
			const idx = filtered.findIndex((item) => item.value === preserved);
			if (idx !== -1) newList.setSelectedIndex(idx);
		}
		this.children[this.selectListChildIndex] = newList;
		this.selectList = newList;
	}

	handleInput(keyData: string): void {
		const kb = getKeybindings();
		const isNav = kb.matches(keyData, "tui.select.up") ||
			kb.matches(keyData, "tui.select.down") ||
			kb.matches(keyData, "tui.select.confirm") ||
			kb.matches(keyData, "tui.select.cancel");
		if (isNav) {
			this.selectList.handleInput(keyData);
			return;
		}
		this.searchInput.handleInput(keyData);
		this.applyFilter(this.searchInput.getValue());
	}
}
/** Level picker: every intent in one list, each entry saying what it means for the
 * selected model. No search field — five or six fixed entries do not need filtering,
 * and typing here would only promise a capability nobody needs. The current entry is
 * pre-selected and marked, so opening the picker and pressing Esc changes nothing.
 * It hands back the intent, never the display label: a label-to-value map would be a
 * second place for the two to drift apart. */
class ThinkingPicker extends Container {
	private list: SelectList;

	constructor(entries: ThinkingEntry[], theme: PickerTheme, commit: (value: string | undefined) => void) {
		super();
		this.addChild(new Text("Thinking level for summarization", 0, 0));
		this.addChild(new Spacer(1));
		this.list = new SelectList(
			entries.map((entry) => ({
				value: entry.value,
				label: `${entry.current ? "✓" : " "} ${entry.label}`,
				description: entry.note,
			})),
			Math.max(1, Math.min(entries.length, 12)),
			selectTheme(theme),
		);
		const index = entries.findIndex((entry) => entry.current);
		if (index >= 0) this.list.setSelectedIndex(index);
		this.list.onSelect = (item) => commit(item.value);
		this.list.onCancel = () => commit(undefined);
		this.addChild(this.list);
		this.addChild(new Spacer(1));
		this.addChild(new Text(theme.fg("dim", "  ↑/↓ select · Enter confirm · Esc cancel"), 0, 0));
	}

	handleInput(data: string): void {
		this.list.handleInput(data);
	}
}

// Retry infrastructure: in-memory chunk cache (C4), hash, length-cap error (C1)
// ============================================================================

/** In-memory cache of summarization results (lives within the pi process —
 * and survives pi's in-process session switches: switchSession/fork/new_session
 * rebind the session but keep this module loaded). Keys carry the run's scope
 * (session id, summarizer ref, refine-call budgets), so a retry reuses
 * already-computed chunks while another session/model/budget recomputes.
 * Chunk-boundary inputs (sumCtx/ratio/safetyBudget/previousSummary) are
 * deliberately NOT part of the scope: they manifest through the content
 * hashes inside the keys. */
const chunkCache = new Map<string, string>();
/** Entries, not sessions; on overflow cacheSet clears the whole map. */
const CHUNK_CACHE_MAX = 400;

/** FNV-1a 32-bit, base36 — compact cache key. */
function fnv1a(s: string): string {
	let h = 0x811c9dc5;
	for (let i = 0; i < s.length; i++) {
		h ^= s.charCodeAt(i);
		h = Math.imul(h, 0x01000193);
	}
	return (h >>> 0).toString(36);
}

function cacheSet(key: string, text: string): void {
	if (chunkCache.size >= CHUNK_CACHE_MAX) chunkCache.clear();
	chunkCache.set(key, text);
}

/** The summarizer's reply hit maxTokens — signal to split the chunk (C1). */
class LengthCapError extends Error {
	constructor(label: string) {
		super(`length cap hit at ${label}`);
		this.name = "LengthCapError";
	}
}

/** A deterministic provider limit — retrying only burns attempts (pi's
 * NON_RETRYABLE provider-limit family: quota/billing/usage limits). */
const NON_RETRYABLE_ERROR_PATTERN = /quota|insufficient|out of budget|usage limit|billing|subscription/i;

// pi's core/virtual-models.ts: VIRTUAL_MODEL_API = "pi-virtual" —
// API id of virtual (router) catalog entries; requests for it fail
// unless routed first. pi does not export the constant publicly,
// hence the local copy; switch to the real import if/when pi exports it.
const VIRTUAL_MODEL_API = "pi-virtual";

/** `settings.model` value that refines with the session's current model. */
const SESSION_MODEL_MARKER = "session";

/** `settings.reasoning` values that are not a level name.
 *
 * `inherit` (the default, stored as absence) means pi's own rule for summarization:
 * send the session's current effective thinking level, exactly as stock compaction
 * does. `none` means send no thinking level at all, so the provider's own default
 * applies — the behaviour of builds before this option existed, now explicit.
 * `null` and `"off"` are the old spellings of "send nothing" and normalize to `none`. */
const REASONING_INHERIT = "inherit";
const REASONING_NONE = "none";

/** The level a settings object names explicitly, when it names one at all. `inherit`
 * and `none` are intents, not levels, so they answer `undefined`. */
function storedLevel(s: CompactorSettings): string | undefined {
	const level = s.reasoning?.trim().toLowerCase();
	if (!level || level === REASONING_INHERIT || level === REASONING_NONE || level === "off") return undefined;
	return level;
}

/** The reserve key an intent owns: the named level, or the "inherit" slot for the
 * no-level case (`none`, and `inherit` on a session that runs no thinking level). */
function reserveKey(level: string | undefined): string {
	return level ?? REASONING_INHERIT;
}

/** Reserve for one level: the user's entry, else the built-in estimate, else the
 * base reserve for a level this build has never heard of. `known` says whether the
 * number came from an estimate, so callers can tell "default" apart from "guessed". */
function headroomFor(s: CompactorSettings, level: string | undefined): { tokens: number; explicit: boolean; known: boolean } {
	const explicit = s.thinkingHeadroom?.[reserveKey(level)];
	if (explicit !== undefined) return { tokens: explicit, explicit: true, known: true };
	if (!level) return { tokens: DEFAULTS.thinkingHeadroom, explicit: false, known: true };
	const builtin = (DEFAULTS.thinkingHeadroomByLevel as Record<string, number>)[level];
	return builtin !== undefined
		? { tokens: builtin, explicit: false, known: true }
		: { tokens: DEFAULTS.thinkingHeadroom, explicit: false, known: false };
}

/** Custom-entry type for the compaction progress log (durable, not sent to LLM). */
const PROGRESS_ENTRY_TYPE = "refine-compact-progress";

// ----------------------------------------------------------------------------
// /compact-model settings list — rows, theme, submenu and value formatting
// ----------------------------------------------------------------------------

/** A registry entry, as accepted by the thinking-level helpers. */
type CatalogModel = Parameters<typeof getSupportedThinkingLevels>[0];

/** Settings row ids (they double as dispatch keys and SettingsList item ids). */
const ROW = {
	model: "model",
	thinking: "thinking",
	thinkingHeadroom: "thinkingHeadroom",
	replyCap: "replyCap",
	promptCap: "promptCap",
	ceiling: "ceiling",
	charsPerToken: "charsPerToken",
} as const;

/** Compact token count for display: 32000 → "32k", 13107 → "13.1k". */
function formatK(tokens: number): string {
	const k = tokens / 1000;
	return `${k >= 100 ? Math.round(k) : Math.round(k * 10) / 10}k`;
}

/** One selectable thinking intent, as the settings row and the picker see it. */
type ThinkingEntry = {
	/** What the picker hands back and the file stores: `inherit`, `none`, or a level. */
	value: string;
	/** Primary column in the picker. */
	label: string;
	/** Second, muted line: what this entry means for the selected model. */
	note: string;
	/** The settings row's value column — a one-line version of `note`. */
	summary: string;
	current: boolean;
};

/** The three levels in play — selected, declared by the model's definition, sent by
 * compaction — resolved once, so the settings row, the picker and the reserve row
 * cannot describe the same state differently. `sent` is undefined when nothing is
 * sent; `titleLevel` is the level the reserve row edits (undefined = no-level slot).
 * "Declared" is what pi's model entry says — never a claim about what the provider
 * can do, which pi does not report. */
function thinkingLevels(args: {
	reasoning: string;
	chosen: string | undefined;
	levels: string[];
	model: CatalogModel | undefined;
	sessionLevel: string | undefined;
}): { entries: ThinkingEntry[]; sent: string | undefined; titleLevel: string | undefined } {
	const { reasoning, chosen, levels, model, sessionLevel } = args;
	const clampTo = (level: string | undefined): string | undefined => {
		if (!level || !model) return undefined;
		const clamped = clampThinkingLevel(model, level as ModelThinkingLevel);
		return clamped === "off" ? undefined : clamped;
	};
	const selectedLevel = reasoning === REASONING_NONE ? undefined : chosen ?? sessionLevel;
	const sent = clampTo(selectedLevel);
	const sessionSent = clampTo(sessionLevel);
	const entries: ThinkingEntry[] = [];
	const add = (entry: Omit<ThinkingEntry, "current">): void => {
		entries.push({ ...entry, current: entry.value === reasoning });
	};

	// Following the session: whatever level pi runs the chat with, so the entry names
	// both — what the session runs and what this model's definition declares.
	add({
		value: REASONING_INHERIT,
		label: REASONING_INHERIT,
		note: !sessionLevel
			? "the session runs no level, so nothing is sent"
			: !model
				? `session: "${sessionLevel}" — no summarizer, so nothing is sent`
				: sessionSent === sessionLevel
					? `follows the session — it runs "${sessionLevel}"`
					: `follows the session — it runs "${sessionLevel}"; this model declares no such level, so compaction sends "${sessionSent ?? "no level"}"`,
		summary: !sessionLevel
			? `${REASONING_INHERIT} · no level`
			: !model
				? `${REASONING_INHERIT} · session ${sessionLevel} · no summarizer`
				: sessionSent === sessionLevel
					? `${REASONING_INHERIT} · session ${sessionLevel}`
					: `${REASONING_INHERIT} · session ${sessionLevel} · not declared`,
	});

	// Sending nothing at all, so the provider's own default applies.
	add({
		value: REASONING_NONE,
		label: REASONING_NONE,
		note: "sends no level — the provider's default applies",
		summary: REASONING_NONE,
	});

	// Every level the model's definition declares, in pi's order.
	for (const level of levels) {
		add({ value: level, label: level, note: "sent as is", summary: level });
	}

	// The selected level, when the definition has since dropped it. It stays in the
	// list: the row shows the selection by value, so dropping it would blank the row
	// while the file still holds it.
	if (chosen && !levels.includes(chosen)) {
		const chosenSent = clampTo(chosen);
		add({
			value: chosen,
			label: chosen,
			note: !model
				? "no summarizer chosen, so nothing is sent"
				: chosenSent
					? `not declared in this model's definition — compaction sends "${chosenSent}"`
					: "not declared in this model's definition, and it declares no level at all — nothing is sent",
			summary: `${chosen} · not declared`,
		});
	}

	return { entries, sent, titleLevel: selectedLevel };
}

/** The SelectList theme shared by every picker here: one definition, so a theme
 * tweak cannot land in the model picker and miss the thinking one. */
function selectTheme(theme: PickerTheme): SelectListTheme {
	return {
		selectedPrefix: (t) => theme.fg("accent", t),
		selectedText: (t) => theme.fg("accent", t),
		description: (t) => theme.fg("muted", t),
		scrollInfo: (t) => theme.fg("muted", t),
		noMatch: (t) => theme.fg("muted", t),
	};
}

/** pi's own SettingsListTheme mapping, mirrored so no internal import is needed. */
function settingsListTheme(theme: PickerTheme): SettingsListTheme {
	return {
		label: (text, selected) => (selected ? theme.fg("accent", text) : text),
		value: (text, selected) => (selected ? theme.fg("accent", text) : theme.fg("muted", text)),
		description: (text) => theme.fg("dim", text),
		cursor: theme.fg("accent", "→ "),
		hint: (text) => theme.fg("dim", text),
	};
}

/** The model menu: "off", "session", then every physical catalog entry. */
function buildModelChoices(
	settings: CompactorSettings,
	available: CatalogModel[],
	sessionLabel: string,
): { labels: string[]; refs: (string | null)[] } {
	const mark = (ref: string | null) => (settings.model === ref ? "  ← current summarizer" : "");
	const labels: string[] = [
		`off — pi's native compaction${mark(null)}`,
		`session — follow the chat's model (current: ${sessionLabel})${mark(SESSION_MODEL_MARKER)}`,
	];
	const refs: (string | null)[] = [null, SESSION_MODEL_MARKER];
	for (const m of available) {
		const ref = `${m.provider}/${m.id}`;
		const ctxK = m.contextWindow > 0 ? `${Math.round(m.contextWindow / 1000)}k ctx` : "ctx ?";
		labels.push(`${ref}   [${ctxK}]${mark(ref)}`);
		refs.push(ref);
	}
	return { labels, refs };
}

/** Confirmation line after a model choice — kept identical in TUI and headless mode. */
function modelSelectionMessage(ref: string | null, sessionLabel: string): string {
	if (ref === SESSION_MODEL_MARKER) return `Summarization will be performed by the session model (${sessionLabel})`;
	if (ref) return `Summarization will be performed by ${ref}`;
	return "Compaction stays on pi's stock behavior (native, no refinement)";
}

/** Numeric rows: which setting each one edits, and how its input is validated.
 * Token budgets are integers (0 allowed); chars-per-token is a ratio ≥ 1. */
type NumericField = "maxPromptTokens" | "maxOutputTokens" | "summaryCeilingTokens" | "charsPerToken" | "thinkingHeadroom";
const NUMERIC_ROWS: Partial<Record<string, { field: NumericField; kind: "int" | "ratio" }>> = {
	[ROW.thinkingHeadroom]: { field: "thinkingHeadroom", kind: "int" },
	[ROW.replyCap]: { field: "maxOutputTokens", kind: "int" },
	[ROW.promptCap]: { field: "maxPromptTokens", kind: "int" },
	[ROW.ceiling]: { field: "summaryCeilingTokens", kind: "int" },
	[ROW.charsPerToken]: { field: "charsPerToken", kind: "ratio" },
};

/** "auto"/empty clears the override, a valid number sets one, anything else is
 * rejected before it can reach the settings file. */
function parseNumericInput(kind: "int" | "ratio", raw: string): number | "auto" | undefined {
	const text = raw.trim().toLowerCase();
	if (!text || text === "auto") return "auto";
	const value = Number(text);
	if (!Number.isFinite(value)) return undefined;
	if (kind === "int") return Number.isSafeInteger(value) && value >= 0 ? value : undefined;
	return value >= 1 ? value : undefined;
}

/** One-line editor shared by every budget row: prefilled with the explicit value
 * (empty when on auto), Enter saves, Esc cancels, invalid input stays open. */
class NumberSubmenu extends Container {
	private readonly input: Input;
	private readonly status: Text;
	private readonly theme: PickerTheme;
	private _focused = false;

	get focused(): boolean {
		return this._focused;
	}
	set focused(value: boolean) {
		this._focused = value;
		this.input.focused = value;
	}

	constructor(
		label: string,
		current: string,
		private readonly kind: "int" | "ratio",
		theme: PickerTheme,
		private readonly done: (value?: string) => void,
	) {
		super();
		this.theme = theme;
		this.addChild(new Text(theme.fg("accent", label), 0, 0));
		this.addChild(new Spacer(1));
		this.input = new Input({ placeholder: "number — empty or auto resets to the formula" });
		this.input.setValue(current === "auto" ? "" : current);
		this.input.onSubmit = (value) => this.submit(value);
		this.input.onEscape = () => this.done(undefined);
		this.addChild(this.input);
		this.addChild(new Spacer(1));
		this.status = new Text(theme.fg("dim", this.hint()), 0, 0);
		this.addChild(this.status);
	}

	private hint(): string {
		return this.kind === "int" ? "  enter save · esc cancel · integer ≥ 0, or auto" : "  enter save · esc cancel · number ≥ 1, or auto";
	}

	private submit(raw: string): void {
		const parsed = parseNumericInput(this.kind, raw);
		if (parsed === undefined) {
			this.status.setText(this.theme.fg("warning", `  not a valid ${this.kind === "int" ? "integer ≥ 0" : "number ≥ 1"} — edit and press enter, or esc`));
			return;
		}
		this.done(parsed === "auto" ? "auto" : String(parsed));
	}

	handleInput(data: string): void {
		this.input.handleInput(data);
	}
}

interface SettingsViewDeps {
	sessionLabel: string;
	/** The session's current effective thinking level (`ctx.thinkingLevel`), i.e. the
	 * level `inherit` would send — and the one its reserve is sized for. */
	sessionLevel: string | undefined;
	available: CatalogModel[];
	/** The summarizer these settings would run on, or undefined for native mode. */
	resolveModel(settings: CompactorSettings): CatalogModel | undefined;
	save(next: CompactorSettings): void;
	notify(message: string): void;
}

/**
 * `/compact-model` in TUI mode: one flat SettingsList (pi's own component) with
 * the model as a submenu and the thinking level as a picker. Budgets are
 * shown with their provenance — explicit, `auto · <derived>`, or a plain default —
 * so the settings file never has to be opened to know what is in effect.
 */
class CompactSettingsView extends Container {
	focused = false;
	private readonly listTheme: SettingsListTheme;
	private list: SettingsList;
	private items: SettingItem[] = [];
	private modelRefs = new Map<string, string | null>();
	/** Levels the selected model's definition declares, as of the last row build —
	 * used by the change handler to say whether the new choice will actually be sent. */
	private levels: string[] = [];

	constructor(
		private settings: CompactorSettings,
		private readonly deps: SettingsViewDeps,
		private readonly theme: PickerTheme,
		private readonly done: () => void,
	) {
		super();
		this.listTheme = settingsListTheme(theme);
		this.addChild(new Text(theme.fg("accent", "pi-refine-compact · settings · changes are saved immediately"), 0, 0));
		this.addChild(new Spacer(1));
		this.list = this.buildList(ROW.model);
		this.addChild(this.list);
	}

	handleInput(data: string): void {
		this.list.handleInput(data);
	}

	/** Rows depend on the chosen model (window size, thinking support), so a
	 * model change rebuilds the list and keeps the cursor on that row. */
	private buildList(selectId: string): SettingsList {
		this.buildRows();
		const list = new SettingsList(
			this.items,
			Math.min(this.items.length, 12),
			this.listTheme,
			(id, value) => this.handleChange(id, value),
			() => this.done(),
		);
		list.selectItem(selectId);
		return list;
	}

	private buildRows(): void {
		const s = this.settings;
		const model = this.deps.resolveModel(s);
		const sumCtx = model && model.contextWindow > 0 ? model.contextWindow : 32768;
		const autoPrompt = Math.min(DEFAULTS.maxPromptTokens, Math.round(sumCtx * 0.5));
		const promptCap = s.maxPromptTokens ?? autoPrompt;
		const autoCeiling = Math.min(Math.round(sumCtx * DEFAULTS.summaryCeilingFraction), Math.round(promptCap * 0.5));

		const { labels, refs } = buildModelChoices(s, this.deps.available, this.deps.sessionLabel);
		const known = refs.findIndex((ref) => (ref ?? null) === (s.model ?? null));
		const modelValue = known !== -1 ? (labels[known] as string) : s.model ? `${s.model} (not in catalog)` : (labels[0] as string);
		// Every label maps to its ref: SettingsList hands the selection back as the
		// label string it stored, so a map holding only the current one silently
		// dropped any other choice (the row looked switched, the file kept the old
		// model, and the next rebuild snapped the display back).
		this.modelRefs = new Map<string, string | null>(labels.map((label, i) => [label, refs[i] ?? null]));
		if (known === -1 && s.model) this.modelRefs.set(modelValue, s.model);

		// Levels the model's own definition declares; "off" is dropped because `none`
		// below states the intent ("send nothing") more precisely, so the list never
		// shows two entries that mean the same thing.
		const levels: string[] = model && model.reasoning !== false
			? getSupportedThinkingLevels(model).filter((level) => level !== "off")
			: [];
		this.levels = levels;
		const thinking = s.reasoning ?? REASONING_INHERIT;
		const chosen = storedLevel(s);
		const sessionLevel = this.deps.sessionLevel && this.deps.sessionLevel !== "off" ? this.deps.sessionLevel : undefined;
		// One picture of the three levels in play — selected, declared, sent — so the
		// row, the picker and the reserve row cannot describe the same state
		// differently.
		const picture = thinkingLevels({ reasoning: thinking, chosen, levels, model, sessionLevel });
		const current = picture.entries.find((entry) => entry.current) ?? picture.entries[0]!;
		const titleLevel = picture.titleLevel;
		const sent = picture.sent;
		// The reserve row edits the entry of the level in its title — the selected one.
		// It is a per-level configuration, not a status display: an entry this model
		// cannot send is still the entry being edited, and the description says what
		// compaction uses instead for as long as that lasts.
		const reserve = headroomFor(s, titleLevel);
		const reserveValue = reserve.explicit
			? String(reserve.tokens)
			: reserve.known
				? `auto · ${formatK(reserve.tokens)}`
				: `default · ${formatK(reserve.tokens)} · unknown level`;
		const reserveTitle = titleLevel ?? "no level";
		const roomNote = !titleLevel
			? " Used when no level is sent."
			: model && !levels.includes(titleLevel)
				? sent
					? ` This model's definition declares no "${titleLevel}", so compaction sends "${sent}" and uses that level's reserve (${formatK(headroomFor(s, sent).tokens)}) for now.`
					: ` This model's definition declares no "${titleLevel}" and declares no other level, so nothing is sent.`
				: "";
		const modelRef = model ? `${model.provider}/${model.id}` : "";
		const undeclaredChosen = model && chosen && !levels.includes(chosen)
			? ` pi's model definition for ${modelRef} declares no "${chosen}" level, so compaction sends the nearest declared level instead — currently "${sent ?? "no level"}". Nothing on this screen adds a level: pick a declared one here, or choose a model that declares it.`
			: "";
		const undeclaredSession = model && !chosen && sessionLevel && sent !== sessionLevel
			? ` The session runs "${sessionLevel}", which this model's definition does not declare, so compaction sends "${sent ?? "no level"}" instead.`
			: "";

		this.items = [
			{
				id: ROW.model,
				label: "Model",
				description: "Who writes the summary. \"session\" reuses the chat's model; \"off\" turns this extension off and leaves /compact to pi.",
				currentValue: modelValue,
				submenu: (_current, done) =>
					new ModelPicker(
						labels.map((label, i) => ({ value: labels[i] as string, label })),
						this.theme,
						(value) => done(value),
					),
			},
			{
				id: ROW.thinking,
				label: "Thinking",
				description: model
					? `Level sent with each summarization call. "inherit" follows the session${sessionLevel ? ` — right now "${sessionLevel}"` : ", which runs no level, so nothing is sent"}; "none" sends nothing at all, leaving the provider's default.${undeclaredChosen}${undeclaredSession}`
					: `Level sent with each summarization call. Pick a summarizer model first: without one nothing is sent${sessionLevel ? ` (the session runs "${sessionLevel}")` : ""}.`,
				currentValue: current.summary,
				submenu: (_current, done) => new ThinkingPicker(picture.entries, this.theme, (value) => done(value)),
			},
			// Budget rows: Enter opens the shared numeric editor; "auto" clears the
			// override, so the displayed value falls back to the derived formula.
			this.numericRow(ROW.thinkingHeadroom, `Thinking room (${reserveTitle})`,
				`Part of the reply set aside for thinking before the summary text starts. Too small and the reply is cut off mid-sentence; too large and there is less room for the summary itself. auto follows the level actually sent (minimal ~1k … max ~32k), and ${formatK(DEFAULTS.thinkingHeadroom)} is used when no level is sent.${roomNote}`,
				reserveValue,
				reserve.explicit ? String(reserve.tokens) : "auto"),
			this.numericRow(ROW.replyCap, "Reply cap",
				"Largest reply one summarization call may produce. auto adds the thinking room to what pi's compaction budget allows, and that budget only exists at compaction time, so the number is not shown here. An explicit value is used as-is, with no thinking room on top.",
				s.maxOutputTokens !== undefined ? String(s.maxOutputTokens) : "auto · at compaction"),
			this.numericRow(ROW.promptCap, "Prompt cap",
				`How much conversation goes into one summarization call: bigger means fewer, longer calls; smaller means more calls that each cost less. auto = min(${formatK(DEFAULTS.maxPromptTokens)}, 50% of the summarizer window).`,
				s.maxPromptTokens !== undefined ? String(s.maxPromptTokens) : model ? `auto · ${formatK(autoPrompt)}` : "auto"),
			this.numericRow(ROW.ceiling, "Ceiling",
				"How large the running summary may grow before it is compressed instead of extended. Compressing costs an extra call and may drop detail. auto = min(35% of the summarizer window, 50% of the prompt cap, 60% of a reply the summarizer can actually write); the last term is applied at compaction time, so the number here can end up lower.",
				s.summaryCeilingTokens !== undefined ? String(s.summaryCeilingTokens) : model ? `auto · ${formatK(autoCeiling)}` : "auto"),
			this.numericRow(ROW.charsPerToken, "Chars/token",
				"A measuring stick for turning characters into token estimates — it changes the estimates, not the size of the result. ~4 for English prose, ~2.4 for Cyrillic with JSON wrappers, ~1.5–2 for CJK; any value ≥ 1, decimals are fine.",
				s.charsPerToken !== undefined ? String(s.charsPerToken) : `${DEFAULTS.charsPerToken} (default)`),
		];
	}

	/** A budget row plus the editor it opens on Enter. `prefill` overrides the stored
	 * value for rows whose field is not one number (the per-level reserves). */
	private numericRow(id: string, label: string, description: string, currentValue: string, prefill?: string): SettingItem {
		const spec = NUMERIC_ROWS[id]!;
		const stored = this.settings[spec.field as keyof CompactorSettings];
		return {
			id,
			label,
			description,
			currentValue,
			submenu: (_current, done) =>
				new NumberSubmenu(
					label,
					prefill ?? (stored !== undefined ? String(stored) : "auto"),
					spec.kind,
					this.theme,
					(value) => done(value),
				),
		};
	}

	private handleChange(id: string, value: string): void {
		const next: CompactorSettings = { ...this.settings };
		switch (id) {
			case ROW.model: {
				const ref = this.modelRefs.get(value);
				if (ref === undefined) return; // submenu cancelled or unknown display
				next.model = ref;
				this.settings = next;
				this.deps.save(next);
				this.deps.notify(modelSelectionMessage(ref, this.deps.sessionLabel));
				this.warnIfLevelUnsupported(next, ref === SESSION_MODEL_MARKER ? "the session model" : ref ?? "this model");
				this.reload(id);
				return;
			}
			case ROW.thinking: {
				// `inherit` is the default and stays out of the file; `none` and a level
				// are choices and are written as themselves.
				next.reasoning = value === REASONING_INHERIT ? undefined : value;
				this.settings = next;
				this.deps.save(next);
				this.deps.notify(
					value === REASONING_INHERIT
						? `Thinking level: inherit (the session's current effective level${this.deps.sessionLevel ? ` — "${this.deps.sessionLevel}"` : ""})`
						: value === REASONING_NONE
							? "Thinking level: none (no level is sent — the provider's own default applies)"
							: `Thinking level: ${value}${this.levels.includes(value) ? "" : " · not declared by this model"}`,
				);
				this.reload(id);
				return;
			}
			default: {
				const spec = NUMERIC_ROWS[id];
				if (!spec) return;
				const parsed = parseNumericInput(spec.kind, value);
				if (parsed === undefined) return; // the editor rejects, this is the backstop
				// The reserve row writes one entry, keyed by the level actually sent:
				// for `inherit` that is the session's current effective level, and the
				// "inherit" slot covers `none` (and a session running no level).
				if (spec.field === "thinkingHeadroom") {
					const inheritedLevel = this.deps.sessionLevel === "off" ? undefined : this.deps.sessionLevel;
					const key = reserveKey(storedLevel(next) ?? (next.reasoning === REASONING_NONE ? undefined : inheritedLevel));
					const map = { ...(next.thinkingHeadroom ?? {}) };
					if (parsed === "auto") delete map[key];
					else map[key] = parsed;
					if (Object.keys(map).length > 0) next.thinkingHeadroom = map;
					else delete next.thinkingHeadroom;
					this.settings = next;
					this.deps.save(next);
					this.deps.notify(parsed === "auto" ? `thinking room (${key}): auto (estimate)` : `thinking room (${key}): ${parsed}`);
					this.reload(id);
					return;
				}
				if (parsed === "auto") delete next[spec.field];
				else next[spec.field] = parsed;
				this.settings = next;
				this.deps.save(next);
				this.deps.notify(parsed === "auto" ? `${spec.field}: auto (formula)` : `${spec.field}: ${parsed}`);
				this.reload(id);
				return;
			}
		}
	}

	/** Rows carry derived values (auto caps, offered thinking levels) that depend on
	 * the settings they edit, so a change rebuilds them. Rebuilding from inside the
	 * list's own input handling is safe: the discarded instance finishes closing its
	 * submenu, and every later key reaches `handleInput` above, i.e. the new list. */
	private reload(selectId: string): void {
		const list = this.buildList(selectId);
		this.children[2] = list;
		this.list = list;
	}

	/** A level the chosen model cannot run is clamped at compaction time, so the
	 * substitution is announced where the model is chosen rather than hours later in
	 * a run. The level may come from the settings or — under `inherit` — from the
	 * session, and the message names the place to change it. Silence when it is
	 * supported: a warning on every model change would be noise. */
	private warnIfLevelUnsupported(next: CompactorSettings, where: string): void {
		const stored = storedLevel(next);
		const inherited = stored === undefined && next.reasoning !== REASONING_NONE;
		const sessionLevel = this.deps.sessionLevel === "off" ? undefined : this.deps.sessionLevel;
		const level = stored ?? (inherited ? sessionLevel : undefined);
		if (!level) return;
		const model = this.deps.resolveModel(next);
		if (!model || model.reasoning === false) return;
		if (getSupportedThinkingLevels(model).includes(level as ModelThinkingLevel)) return;
		this.deps.notify(
			inherited
				? `pi-refine-compact: thinking "${level}" is inherited from the session and isn't declared in ${where}'s model definition — compaction will use the nearest declared level; change it with /thinking`
				: `pi-refine-compact: thinking "${level}" isn't declared in ${where}'s model definition — compaction will use the nearest declared level until you pick another in /compact-model`,
		);
	}
}
// ============================================================================
// /compact-model command — summarizer settings (model + thinking level)
// ============================================================================

export default function piRefineCompactExtension(pi: ExtensionAPI) {
	// Live progress lines rendered in the transcript. Entries are stored in the
	// session via pi.appendEntry() and are NOT part of the model context —
	// the documented way to emit durable, non-LLM-visible output.
	pi.registerEntryRenderer<{ message: string }>(PROGRESS_ENTRY_TYPE, (entry, _opts, theme) =>
		new Text(theme.fg("accent", `▸ refine-compact · ${entry.data?.message ?? ""}`), 0, 0),
	);

	pi.registerCommand("compact-model", {
		description: "Summarizer settings for compaction (/compact summarization)",
		handler: async (_args, ctx) => {
			const current = readSettings((m) => ctx.ui.notify(`pi-refine-compact: ${m}`, "warning"));
			const available = ctx.modelRegistry.getAvailable().filter((m) => m.api !== VIRTUAL_MODEL_API);

			// The saved ref may name a virtual (router) model — such entries are
			// filtered out of the list below — so warn before the menu hides it.
			if (current.model) {
				const currentRef = parseModelRef(current.model);
				const currentFound = currentRef ? ctx.modelRegistry.find(currentRef.provider, currentRef.id) : undefined;
				if (currentFound && currentFound.api === VIRTUAL_MODEL_API) {
					ctx.ui.notify(`pi-refine-compact: current summarizer ${current.model} is a virtual (router) model — pick a physical model below`, "warning");
				}
			}
			const sessionLabel = ctx.model ? `${ctx.model.provider}/${ctx.model.id}` : "(no model)";

			// Outside the interactive TUI there are no custom components: keep the
			// plain model dialog, which is all the non-TUI surfaces can show.
			if (ctx.mode !== "tui") {
				const { labels, refs } = buildModelChoices(current, available, sessionLabel);
				const sel = await ctx.ui.select("Model for compaction summarization", labels, {});
				if (sel === undefined) return; // cancelled
				const idx = labels.indexOf(sel);
				if (idx === -1) return;
				writeSettings({ ...current, model: refs[idx] ?? null });
				ctx.ui.notify(modelSelectionMessage(refs[idx] ?? null, sessionLabel));
				return;
			}

			const resolveModel = (s: CompactorSettings): CatalogModel | undefined => {
				if (!s.model) return undefined; // native compaction
				if (s.model === SESSION_MODEL_MARKER) return ctx.model;
				const ref = parseModelRef(s.model);
				return ref ? ctx.modelRegistry.find(ref.provider, ref.id) : undefined;
			};

			await ctx.ui.custom<void>((_tui, theme, _keybindings, done) =>
				new CompactSettingsView(
					current,
					{
						sessionLabel,
						sessionLevel: ctx.thinkingLevel,
						available,
						resolveModel,
						save: (next) => writeSettings(next),
						notify: (message) => ctx.ui.notify(message),
					},
					theme as unknown as PickerTheme,
					() => done(),
				),
			);
		},
	});

	// ==========================================================================
	// Compaction hook: replace the summary generator
	// ==========================================================================

	pi.on("session_before_compact", async (event, ctx) => {
		const settings = readSettings((m) => ctx.ui.notify(`pi-refine-compact: ${m}`, "warning"));
		if (!settings.model) return; // default — pi's stock behavior

		const sessionMode = settings.model === SESSION_MODEL_MARKER;
		const modelRef = sessionMode ? undefined : parseModelRef(settings.model);
		// Session mode captures ctx.model exactly once here: the active model may
		// change while the compaction runs, but the run stays on the captured one.
		const found = sessionMode ? ctx.model : modelRef ? ctx.modelRegistry.find(modelRef.provider, modelRef.id) : undefined;
		if (!found) {
			// Session mode with no chat model is the mode's natural empty case —
			// native compaction is the right outcome: one info line, no nag.
			// A vanished explicit ref is a broken promise — warn. Never silent.
			if (sessionMode) {
				ctx.ui.notify("pi-refine-compact: session: no model — native compaction", "info");
			} else {
				ctx.ui.notify(`pi-refine-compact: model ${settings.model} not found — using stock compaction`, "warning");
			}
			return;
		}

		// A virtual (router) model cannot complete requests directly — using it
		// as the summarizer would fail the whole compaction. Loud fallback to
		// stock, same pattern as the "not found" branch above.
		if (found.api === VIRTUAL_MODEL_API) {
			ctx.ui.notify(`pi-refine-compact: ${found.provider}/${found.id} is a virtual (router) model and can't complete requests directly — using stock compaction`, "warning");
			return;
		}
		const model = found;
		const resolvedRef = `${model.provider}/${model.id}`;

		const { preparation, customInstructions, signal } = event;
		const { messagesToSummarize, turnPrefixMessages, tokensBefore, firstKeptEntryId, previousSummary } = preparation;

		const allMessages: AgentMessage[] = [...messagesToSummarize, ...turnPrefixMessages];
		if (allMessages.length === 0) return; // nothing to summarize — let stock decide

		// Unknown context window: conservative 32k fallback (32 000 tokens, not 32 KiB)
		// so an undersized local model never gets an oversized chunk.
		const sumCtx = model.contextWindow > 0 ? model.contextWindow : 32000;
		const mainCtx = ctx.model && ctx.model.contextWindow > 0 ? ctx.model.contextWindow : sumCtx;
		// Formula: ratio = ceil(mainCtx / sumCtx); at least `ratio` chunks.
		const ratio = Math.max(1, Math.ceil(mainCtx / sumCtx));
		// Safety headroom for instruction prompts + previous summary + the reply.
		// pi's own compaction.reserveTokens (with modelOverrides applied) comes in
		// through preparation.settings; it describes the summarizer's reply margin here.
		const reserveTokens = preparation.settings?.reserveTokens ?? 16384;
		// The chunk budget is capped too, so a chunk never overflows the summarizer
		// by itself (see maxPromptTokens).
		const safetyBudget = Math.max(8000, Math.min(50000, Math.floor((sumCtx - reserveTokens) * 0.75)));

		// --- Configurable budgets (auto formulas when not set) -----------------
		// Auto: 32k for unknown/small windows (legacy hardcoded cap); for large
		// KNOWN windows the cap grows above 32k so it does not fight the chunk
		// budget — a 50k-token chunk in a 1M context must not be forced to split
		// into two ~25k sequential GPU calls (slow, and with reasoning models
		// each call pays extra thinking latency). Never above half the window:
		// char-based estimates undershoot real tokenizer counts.
		const maxPromptTokens = settings.maxPromptTokens ?? Math.min(
			Math.floor(sumCtx * 0.5),
			DEFAULTS.maxPromptTokens < Math.floor(sumCtx * 0.5)
				? Math.max(DEFAULTS.maxPromptTokens, safetyBudget + 8192)
				: DEFAULTS.maxPromptTokens,
		);
		// maxTokens for summarizer calls. reserveTokens is calibrated for the MAIN
		// model; for a small summarizer the API can reject too-large limits, hence
		// the explicit setting. Auto: 80% of reserveTokens with a 2048 floor —
		// clamped to the headroom the chunk leaves in the summarizer's window
		// (hard ceiling wins when even the floor does not fit).
		// Thinking level, three intents: `inherit` (default) sends the session's
		// current effective level, exactly as stock compaction does — pi's own rule
		// in createSummarizationOptions; `none` sends no level at all, so the
		// provider's own default applies; anything else is the level to send. The
		// session level is captured once, here, so a level change mid-run cannot
		// alter a request that is already in flight.
		const sessionLevel = ctx.thinkingLevel && ctx.thinkingLevel !== "off" ? ctx.thinkingLevel : undefined;
		const requested = settings.reasoning === REASONING_NONE
			? undefined
			: storedLevel(settings) ?? sessionLevel;
		const levelOrigin: "settings" | "session" | "none" = settings.reasoning === REASONING_NONE
			? "none"
			: storedLevel(settings) ? "settings" : "session";
		// The settings may name a level this build has never heard of (pi ships new
		// ones), so the cast is a promise the compiler cannot keep: clampThinkingLevel
		// is what actually decides, using the model's real list.
		let reasoning: Exclude<ModelThinkingLevel, "off"> | undefined;
		let clampedFrom: string | undefined;
		if (requested) {
			const clamped = clampThinkingLevel(model, requested as ModelThinkingLevel);
			// The message needs the reserve, which is only known below — remember the
			// mismatch and report it once both numbers exist.
			if (clamped !== requested) clampedFrom = requested;
			reasoning = clamped === "off" ? undefined : clamped;
		}
		const modelMaxTokens = model.maxTokens > 0 ? model.maxTokens : Number.POSITIVE_INFINITY;
		const maxTokensHardCeiling = Math.max(512, sumCtx - maxPromptTokens - 1000);
		const visibleTokens =
			settings.maxOutputTokens ??
			(maxTokensHardCeiling < DEFAULTS.maxOutputTokensFloor
				? maxTokensHardCeiling
				: Math.min(maxTokensHardCeiling, Math.max(DEFAULTS.maxOutputTokensFloor, Math.floor(reserveTokens * 0.8))));
		// Thinking shares maxTokens with the visible summary, so the reply cap has to
		// carry both. The reserve follows the level actually sent, not the one the
		// settings name: the provider spends its thinking tokens for the level it
		// receives, so a level clamped for this model brings its own number rather
		// than the number tuned for a level this model cannot run. "inherit" sends
		// nothing and keeps the base reserve; an explicit entry overrides any level
		// without a floor — 0 is a choice.
		const reserve = headroomFor(settings, reasoning);
		const headroom = reserve.tokens;
		if (clampedFrom) {
			// Say where the level came from: an inherited level is changed in pi
			// (/thinking), a chosen one in our own settings list.
			const origin = levelOrigin === "session"
				? "inherited from the session — change it with /thinking"
				: "set in /compact-model — change it there";
			ctx.ui.notify(
				`pi-refine-compact: thinking "${clampedFrom}" (${origin}) is not declared in ${resolvedRef}'s model definition — using "${reasoning ?? "no level"}" and its own reserve (${headroom} tokens)`,
				"warning",
			);
		}
		if (reasoning && !reserve.known) {
			ctx.ui.notify(
				`pi-refine-compact: thinking level "${reasoning}" has no reserve in this version — using the ${headroom}-token default, so answers may be shorter than usual. Set one for it in /compact-model → Thinking room`,
				"warning",
			);
		}
		const maxTokens =
			settings.maxOutputTokens ??
			Math.min(maxTokensHardCeiling, modelMaxTokens, visibleTokens + headroom);
		if (settings.maxOutputTokens !== undefined && settings.maxOutputTokens > maxTokensHardCeiling) {
			ctx.ui.notify(
				`pi-refine-compact: maxOutputTokens (${settings.maxOutputTokens}) exceeds the model's free headroom (~${maxTokensHardCeiling}) — the provider may reject the request`,
				"warning",
			);
		}
		if (settings.maxOutputTokens !== undefined && reasoning) {
			// The explicit cap is used as-is (see README): say so instead of silently
			// leaving thinking to eat into the reply the user sized themselves.
			ctx.ui.notify(
				`pi-refine-compact: explicit maxOutputTokens (${settings.maxOutputTokens}) is used as-is — no ${headroom}-token thinking headroom is added for reasoning "${reasoning}"`,
				"warning",
			);
		}
		// C2: when the accumulated summary outgrows this ceiling, the checkpoint
		// itself is compressed. Auto: 35% of the summarizer's context, bounded by
		// the prompt cap AND by the visible reply budget (visibleTokens): an update
		// reply must PRESERVE the accumulated summary, so a reply longer than what
		// the model can actually write would deterministically hit stop:"length" —
		// it cannot be fixed by splitting the chunk (the summary does not shrink).
		// visibleTokens excludes the thinking allowance: thinking shares maxTokens
		// with the text but produces none, so measuring the summary against
		// maxTokens would permit a summary the reply cannot carry (e.g. 17695 vs a
		// visible budget of 13107 at thinking "high"). The reply fraction (60% of
		// visibleTokens) leaves room for the new chunk's additions inside the same
		// reply; THIS FRACTION IS SHARED with compressAccToBudget below — a
		// deliberate single knob, do not diverge. E.g. a 1M-ctx summarizer
		// previously yielded accCeiling 16000 > maxTokens 13107 — guaranteed caps.
		const accReplyFraction = 0.6;
		const visibleReplyCeiling = Math.floor(visibleTokens * accReplyFraction);
		const autoCeiling = Math.min(
			Math.floor(sumCtx * DEFAULTS.summaryCeilingFraction),
			Math.floor(maxPromptTokens * 0.5),
			visibleReplyCeiling,
		);
		// An explicit ceiling is the user's call and is never clamped — but a value
		// above what one answer can carry defeats the reason the ceiling exists, so
		// say so once per run instead of letting it surface as a cut-off reply.
		const accCeiling = settings.summaryCeilingTokens ?? autoCeiling;
		if (settings.summaryCeilingTokens !== undefined && settings.summaryCeilingTokens > visibleReplyCeiling) {
			ctx.ui.notify(
				`pi-refine-compact: summaryCeilingTokens ${settings.summaryCeilingTokens} is above the ${visibleReplyCeiling}-token answer limit — a reply carrying this summary will be cut off and the update may fail; value used as-is`,
				"warning",
			);
		}
		// Chars-per-token estimate for this conversation's language (see
		// approxTokensOfChars). Default 3: tuned for Cyrillic prose + JSON wrappers.
		const charsPerToken = settings.charsPerToken ?? DEFAULTS.charsPerToken;

		// Cache scope for this run: session id, summarizer ref and the budgets the
		// refine call uses. Structural (not hashed): a 32-bit hash collision must
		// not silently restore cross-session reuse. The session id in the scope
		// means a fork/clone of a long session recomputes its cache instead of
		// reusing it — accepted trade-off (isolation over reuse).
		const cacheScope = [
			ctx.sessionManager.getSessionId(),
			resolvedRef,
			maxPromptTokens,
			maxTokens,
			// Keyed by what is sent: a clamped level, or the single "no level" case that
			// `none` and a session running no level share — identical requests, identical
			// cache entries.
			reasoning ?? "no-level",
			accCeiling,
			charsPerToken,
		].join("|");

		// maxPromptTokens resolved above (budgets block); passed so chunking
		// directly respects the prompt cap without preemptive splits.
		// Replace image blocks with short text tags before sizing AND serialization:
		// pi's serializer drops images, so their base64 must never count as prompt
		// size (it inflated chunk plans by orders of magnitude), while a compact
		// reference keeps the checkpoint aware that an image existed.
		const summaryMessages = messagesForSummary(allMessages);
		const chunks = chunkByTurns(summaryMessages, ratio, sumCtx, safetyBudget, previousSummary, charsPerToken, maxPromptTokens);
		const totalChars = chunks.reduce((acc, c) => acc + approxChars(c), 0);
		// Progress ledger for the transcript (durable session entries, not the
		// model context): model + plan first, then one line per milestone.
		const chunkSizes = chunks.map((c) => approxChars(c));
		const totalSize = chunkSizes.reduce((a, b) => a + b, 0);
		let currentChunk = 0;
		const startedAt = Date.now();
		const progress = (message: string): void => {
			try {
				pi.appendEntry(PROGRESS_ENTRY_TYPE, { message });
			} catch {
				// Session mid-mutation or exotic mode — degrade to a notification.
				ctx.ui.notify(`pi-refine-compact: ${message}`, "info");
			}
		};
		const progressStatus = (): string => {
			// Completed chunks only — the in-flight chunk must not inflate the %.
			const done = chunkSizes.slice(0, currentChunk - 1).reduce((a, b) => a + b, 0);
			const pct = totalSize > 0 ? Math.round((done / totalSize) * 100) : 0;
			return `chunk ${currentChunk}/${chunks.length} (~${pct}%)`;
		};

		let acc = previousSummary ?? "";
		// Two buckets, one rule: a reply that produced text is "accepted", anything
		// else that still reported usage (length caps, provider errors) is
		// "discarded" — it was paid for and then split, shrunk or retried away.
		const usageAccepted: UsageLike[] = [];
		const usageDiscarded: UsageLike[] = [];
		const recordUsage = (response: unknown, accepted: boolean): void => {
			const u = (response as { usage?: UsageLike }).usage;
			if (u) (accepted ? usageAccepted : usageDiscarded).push(u);
		};
		let retrySplits = 0;
		let shrinkCount = 0;
		let cacheHits = 0;

		const extractText = (response: unknown): string => {
			const content = (response as { content?: Array<{ type: string; text?: string }> }).content ?? [];
			return content
				.filter((c) => c.type === "text" && typeof c.text === "string")
				.map((c) => c.text as string)
				.join("\n")
				.trim();
		};

		/** Abort-aware backoff sleep (pi-style: exponential, capped at 60 s). */
		const sleepMs = (ms: number) =>
			new Promise<void>((resolve) => {
				const t = setTimeout(() => {
					signal?.removeEventListener("abort", onAbort);
					resolve();
				}, ms);
				const onAbort = () => {
					clearTimeout(t);
					resolve();
				};
				signal?.addEventListener("abort", onAbort, { once: true });
			});

		/** One LLM call with pi-style resilience: up to RETRY_ATTEMPTS tries with
		 * exponential backoff for transient failures (`stop:"error"`, empty reply,
		 * provider ghost aborts); non-retryable errors (quota/billing) and
		 * `stop:"length"` (LengthCapError) fail immediately; a real signal abort
		 * cancels the compaction. Mirrors pi's default retry policy
		 * (maxRetries 3, baseDelayMs 1000, exponential, cap 60s), which the
		 * extension bypasses by calling modelRegistry.streamSimple directly. */
		async function callSummarizer(promptText: string, label: string): Promise<string> {
			let lastErr = "unknown";
			for (let attempt = 1; attempt <= DEFAULTS.retryAttempts; attempt++) {
				if (signal?.aborted) throw new Error("Compaction cancelled");
				const response = await ctx.modelRegistry.streamSimple(
					model,
					{
						systemPrompt: SYSTEM_PROMPT,
						messages: [{ role: "user", content: [{ type: "text", text: promptText }], timestamp: Date.now() }],
					},
					{
						maxTokens,
						signal,
						cacheRetention: "none",
						sessionId: uuidv7(),
						// Explicit level: thinking shares maxTokens with the visible
						// summary on every provider, so an uncontrolled default can
						// starve the answer. Omitted for non-thinking models.
						// streamSimple (not complete): only it maps `reasoning` to the
						// provider's reasoning effort; complete drops it.
							...(reasoning !== undefined ? { reasoning } : {}),
					},
				).result();
				const stop = (response as { stopReason?: string }).stopReason;
				// stop:"aborted" normally means real cancellation (signal aborted) — fatal.
				// Some providers also surface it when the connection drops mid-stream with
				// the signal still live; treat that as a transient error rather than
				// killing the whole compaction run.
				if (stop === "aborted") {
					if (signal?.aborted) throw new Error("Compaction cancelled");
					recordUsage(response, false);
					lastErr = "reply aborted by provider";
				} else if (stop === "error") {
					lastErr = (response as { errorMessage?: string }).errorMessage ?? "LLM error";
					recordUsage(response, false);
					// A deterministic provider limit (quota/billing) will not heal on
					// retry — fail fast instead of burning the remaining attempts.
					if (NON_RETRYABLE_ERROR_PATTERN.test(lastErr)) {
						throw new Error(`pi-refine-compact: ${label}: ${lastErr}`);
					}
				} else if (stop === "length") {
					recordUsage(response, false);
					throw new LengthCapError(label);
				} else {
					const text = extractText(response);
					if (text) {
						recordUsage(response, true);
						return text;
					}
					recordUsage(response, false);
					lastErr = "empty summary";
				}
				// Transient failure: more attempts left → notify and back off.
				if (attempt < DEFAULTS.retryAttempts) {
					const delayMs = Math.min(DEFAULTS.retryMaxDelayMs, DEFAULTS.retryBaseDelayMs * 2 ** (attempt - 1));
					ctx.ui.notify(`pi-refine-compact: ${label} failed (${lastErr}) — retry ${attempt + 1}/${DEFAULTS.retryAttempts} in ${delayMs / 1000}s`, "warning");
					progress(`${progressStatus()} (${resolvedRef}) — retrying in ${delayMs / 1000}s: ${lastErr}`);
					await sleepMs(delayMs);
					progress(`${progressStatus()} — retrying ${attempt + 1} / ${DEFAULTS.retryAttempts}`);
					if (signal?.aborted) throw new Error("Compaction cancelled");
				}
			}
			throw new Error(`pi-refine-compact: ${label}: ${lastErr}`);
		}

		/** Refine one chunk; on length-cap — split shallow, or shrink the running summary when deep (C1). */
		async function refineChunk(chunk: AgentMessage[], rawAcc: string | undefined, depth: number, retriedShrink = false): Promise<string> {
			const accText = rawAcc ?? "";
			const convText = serializeConversation(convertToLlm(chunk));
			const key = `R|${cacheScope}|${fnv1a(convText)}|${fnv1a(accText)}|${fnv1a(customInstructions ?? "")}`;
			const cached = chunkCache.get(key);
			if (cached !== undefined) {
				cacheHits++;
				return cached;
			}
			let promptText = `<conversation>\n${convText}\n</conversation>\n\n`;
			if (accText) promptText += `<previous-summary>\n${accText}\n</previous-summary>\n\n`;
			promptText += accText ? UPDATE_PROMPT : INITIAL_PROMPT;
			if (customInstructions) promptText += `\n\nAdditional focus: ${customInstructions}`;
			// Preemptive split BEFORE the call: if the serialized prompt is already near
			// the cap — cut the chunk at turn boundaries and refine each half.
			// (LengthCapError = stop:"length", while exceed_context_size_error =
			// stop:"error" — a different path; so the cap must fire here.)
			if (approxTokensOfChars(promptText.length, charsPerToken) > maxPromptTokens && depth < 3) {
				const halves = splitInto2(chunk, charsPerToken);
				if (halves) {
					retrySplits++;
					ctx.ui.notify(`pi-refine-compact: prompt > ${maxPromptTokens} tok. — preemptive split (level ${depth + 1})`, "info");
					progress(`${progressStatus()} — prompt > ${maxPromptTokens} tok., preemptive split (level ${depth + 1})`);
					let local = accText;
					for (const half of halves) local = await refineChunk(half, local, depth + 1);
					cacheSet(key, local);
					return local;
				}
			}
			try {
				const text = await callSummarizer(promptText, depth === 0 ? "chunk" : `chunk-split-l${depth}`);
				cacheSet(key, text);
				return text;
			} catch (e) {
				if (e instanceof LengthCapError) {
					// Deep level (depth ≥ 2): the split depth is exhausted, and splitting
					// cannot help anyway when the REPLY (acc + new material) outgrew
					// maxTokens — shrink the accumulated summary and retry the same
					// chunk once with a smaller running summary.
					if (depth >= 2 && accText && !retriedShrink) {
						const shrunken = await compressAccToBudget(accText);
						if (shrunken.length < accText.length) {
							shrinkCount++;
							ctx.ui.notify(`pi-refine-compact: reply hit maxTokens with a large running summary — compressed it and retrying the chunk`, "info");
							return refineChunk(chunk, shrunken, depth, true);
						}
					}
					// Shallow level: split the chunk at turn boundaries and re-summarize.
					if (depth < 2) {
						const halves = splitInto2(chunk, charsPerToken);
						if (halves) {
							retrySplits++;
							ctx.ui.notify(`pi-refine-compact: chunk hit the length cap — split at turn boundaries (level ${depth + 1})`, "info");
							progress(`${progressStatus()} — reply hit maxTokens, length-cap split (level ${depth + 1})`);
							let local = accText;
							for (const half of halves) local = await refineChunk(half, local, depth + 1);
							cacheSet(key, local);
							return local;
						}
					}
				}
				throw e;
			}
		}

		/** C2: the accumulated summary outgrew its ceiling — compact the checkpoint itself. */
		async function compressAccIfNeeded(accText: string): Promise<string> {
			if (!accText) return accText;
			const accTokens = approxTokensOfChars(accText.length, charsPerToken);
			if (accTokens <= accCeiling) return accText;
			const key = `C|${cacheScope}|${fnv1a(accText)}`;
			const cached = chunkCache.get(key);
			if (cached !== undefined) {
				cacheHits++;
				return cached;
			}
			ctx.ui.notify(`pi-refine-compact: summary exceeded its ceiling (${accTokens} > ${accCeiling} tok.) — intermediate compression`, "info");
			const targetTokens = Math.max(2000, Math.ceil(accTokens * 0.6));
			const promptText = `<checkpoint>\n${accText}\n</checkpoint>\n\n${COMPRESS_PROMPT.replace("__TARGET__", String(targetTokens))}`;
			try {
				const text = await callSummarizer(promptText, "checkpoint-compress");
				cacheSet(key, text);
				return text;
			} catch (e) {
				// Degraded mode: a failed checkpoint compression must not kill the whole
				// compaction — continue with the oversized summary (deterministic failures
				// like a length cap would otherwise repeat on every retry).
				ctx.ui.notify(
					`pi-refine-compact: checkpoint compression failed (${e instanceof Error ? e.message : String(e)}) — continuing with the uncompressed summary`,
					"warning",
				);
				return accText;
			}
		}

		/** Shrink the running summary so an update reply fits into the visible
		 * reply budget: target = 60% of visibleTokens (the thinking allowance is
		 * not text). Non-fatal — returns the input unchanged on
		 * failure so the caller can decide. */
		async function compressAccToBudget(accText: string): Promise<string> {
			if (!accText) return accText;
			const accTokens = approxTokensOfChars(accText.length, charsPerToken);
			const target = Math.floor(visibleTokens * accReplyFraction);
			if (accTokens <= target) return accText;
			const key = `S|${cacheScope}|${fnv1a(accText)}`;
			const cached = chunkCache.get(key);
			if (cached !== undefined) return cached;
			const promptText = `<checkpoint>\n${accText}\n</checkpoint>\n\n${COMPRESS_PROMPT.replace("__TARGET__", String(target))}`;
			try {
				const text = await callSummarizer(promptText, "checkpoint-shrink");
				cacheSet(key, text);
				return text;
			} catch (e) {
				ctx.ui.notify(
					`pi-refine-compact: summary shrink failed (${e instanceof Error ? e.message : String(e)})`,
					"warning",
				);
				return accText;
			}
		}

		// Model + plan up front, one durable line per chunk, and a run summary —
		// all in the transcript (appendEntry), never in the LLM context.
		// Plan line: who, which mode, which window, how the input is served.
		// Explicit caps only — auto values are model-derived constants, noise otherwise.
		const capsNote =
			settings.maxPromptTokens !== undefined || settings.maxOutputTokens !== undefined
				? ` · cap ${Math.round(maxPromptTokens / 1000)}k prompt / ${Math.round(maxTokens / 1000)}k reply`
				: "";
		progress(
			`summarizing with ${resolvedRef}${sessionMode ? " (session mode)" : ""} · summarizer ctx ${Math.round(sumCtx / 1000)}k · ` +
				`${chunks.length} chunk${chunks.length === 1 ? "" : "s"} × ~${Math.round(totalChars / charsPerToken / chunks.length / 1000)}k tok${capsNote}`,
		);
		for (let i = 0; i < chunks.length; i++) {
			if (signal?.aborted) throw new Error("Compaction cancelled");
			currentChunk = i + 1;
			progress(progressStatus());
			acc = await compressAccIfNeeded(acc);
			acc = await refineChunk(chunks[i], acc, 0);
			progress(progressStatus() + " — chunk done");
		}
		const inK = Math.round(totalChars / charsPerToken / 1000);
		const outK = Math.round(acc.length / charsPerToken / 1000);
		const cutPct = inK > 0 ? Math.max(0, Math.round((1 - outK / inK) * 100)) : 0;
		progress(
			`completed · ~${inK}k in → ~${outK}k out (${cutPct}% cut) · chunks: ${chunks.length} · splits: ${retrySplits} · shrinks: ${shrinkCount} · ` +
			`${Math.round((Date.now() - startedAt) / 1000)}s`,
		);

		if (!acc) throw new Error("pi-refine-compact: no summary produced");

		// --- File ops (same as stock) -----------------------------------------
		const fileOps = preparation.fileOps;
		const modified = new Set([...fileOps.edited, ...fileOps.written]);
		const readFiles = [...fileOps.read].filter((f) => !modified.has(f)).sort();
		const modifiedFiles = [...modified].sort();
		// C5: freshness marker — the summary describes only the compacted part of the
		// history; newer events remain in the kept messages.
		const nowIso = new Date().toISOString();
		const stamp = `${nowIso.slice(0, 10)} ${nowIso.slice(11, 16)} UTC`;
		let summary = `> Checkpoint ${stamp} — summary of the compacted prefix. Newer state may live in the recent kept messages.\n\n${acc}`;
		const sections: string[] = [];
		if (readFiles.length > 0) sections.push(`<read-files>\n${readFiles.join("\n")}\n</read-files>`);
		if (modifiedFiles.length > 0) sections.push(`<modified-files>\n${modifiedFiles.join("\n")}\n</modified-files>`);
		if (sections.length > 0) summary += `\n\n${sections.join("\n\n")}`;

		return {
			compaction: {
				summary,
				firstKeptEntryId,
				tokensBefore,
				// pi adds this to the session's usage totals, so it is the money truth:
				// accepted + discarded (retries and length-capped replies were paid for).
				usage: combineUsage([...usageAccepted, ...usageDiscarded]),
				details: {
					readFiles,
					modifiedFiles,
					refineCompactModel: resolvedRef,
					chunks: chunks.length,
					retrySplits,
					shrinkCount,
					cacheHits,
					// Two independent numbers behind the single total above.
					usageAccepted: combineUsage(usageAccepted),
					usageDiscarded: combineUsage(usageDiscarded),
					budgets: {
						maxPromptTokens,
						// The request cap carries the visible budget plus the thinking
						// allowance; visibleOutputTokens is what the summary itself may use.
						maxOutputTokens: maxTokens,
						visibleOutputTokens: visibleTokens,
						thinkingHeadroom: headroom,
						// The level actually sent (never a level name when nothing was
						// sent) and where it came from, so a file saying `reasoning: "none"`
						// cannot look like an ignored "inherit" in the post-mortem.
						reasoning: reasoning ?? REASONING_NONE,
						reasoningSource: levelOrigin,
						summaryCeilingTokens: accCeiling,
						charsPerToken,
					},
				},
			},
		};
	});
}

// ============================================================================
// Image placeholders: summarize images as compact references, never base64
// ============================================================================

/** Bytes in a base64 payload, discounting '=' padding. */
function base64Bytes(data: string): number {
	const padding = data.endsWith("==") ? 2 : data.endsWith("=") ? 1 : 0;
	return Math.max(0, Math.floor((data.length * 3) / 4) - padding);
}

function formatImageSize(bytes: number): string {
	if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
	return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

/** Keep a reference on one line and short, so a tag never becomes a chunk of its own. */
function clipRef(ref: string): string {
	const oneLine = ref.replace(/\s+/g, " ").trim();
	return oneLine.length > 160 ? `${oneLine.slice(0, 157)}...` : oneLine;
}

type ToolCallRef = { name?: string; path?: string; url?: string };

/** pi stores no caption or path on an image block itself. Recover what the
 *  session carries next to it: the tool call's path (read and friends) or url,
 *  or the <file name="…"> reference pi emits for @image attachments. */
function imageTag(
	block: Record<string, unknown>,
	message: AgentMessage,
	userFileRef: string | undefined,
	toolCalls: Map<string, ToolCallRef>,
): string {
	const mimeType = typeof block.mimeType === "string" ? block.mimeType : "image";
	const data = typeof block.data === "string" ? block.data : "";
	const parts = [mimeType, formatImageSize(base64Bytes(data))];
	let ref = userFileRef;
	if (!ref && message.role === "toolResult") {
		const call = toolCalls.get(String((message as { toolCallId?: unknown }).toolCallId ?? ""));
		ref = call?.path ?? call?.url;
		if (!ref && call?.name) parts.push(`tool: ${clipRef(call.name)}`);
	}
	if (ref) parts.push(clipRef(ref));
	return `[image: ${parts.join(", ")}]`;
}

/** File paths from pi's <file name="…"> text blocks, in image-attachment order. */
function fileRefsInContent(content: unknown[]): string[] {
	const refs: string[] = [];
	for (const block of content) {
		if (!block || typeof block !== "object") continue;
		const b = block as Record<string, unknown>;
		if (b.type !== "text" || typeof b.text !== "string") continue;
		for (const match of b.text.matchAll(/<file name="([^"]+)"/g)) refs.push(match[1]);
	}
	return refs;
}

/**
 * Replace image blocks with short text tags before chunking and serialization.
 * pi's serializeConversation drops image blocks (contentText keeps text only),
 * so counting their base64 was pure phantom size — one screenshot could look
 * like half a million tokens and become its own chunk, forcing one extra
 * summarizer round-trip per image. The tags also keep the checkpoint aware a
 * concrete image existed, with a path/reference when one is recoverable.
 *
 * Never mutates the input messages: the kept tail and session storage retain
 * the real image blocks.
 */
function messagesForSummary(messages: AgentMessage[]): AgentMessage[] {
	const toolCalls = new Map<string, ToolCallRef>();
	for (const m of messages) {
		if (m.role !== "assistant") continue;
		const content = (m as { content?: unknown }).content;
		if (!Array.isArray(content)) continue;
		for (const block of content) {
			if (!block || typeof block !== "object") continue;
			const b = block as Record<string, unknown>;
			if (b.type !== "toolCall" || typeof b.id !== "string") continue;
			const args = b.arguments && typeof b.arguments === "object" ? (b.arguments as Record<string, unknown>) : undefined;
			toolCalls.set(b.id, {
				name: typeof b.name === "string" ? b.name : undefined,
				path: typeof args?.path === "string" ? args.path : undefined,
				url: typeof args?.url === "string" ? args.url : undefined,
			});
		}
	}

	let changed = false;
	const out = messages.map((m) => {
		const content = (m as { content?: unknown }).content;
		if (!Array.isArray(content)) return m;
		const hasImage = content.some((block) => !!block && typeof block === "object" && (block as { type?: unknown }).type === "image");
		if (!hasImage) return m;
		const userRefs = m.role === "user" ? fileRefsInContent(content) : [];
		let imageIndex = 0;
		const next = content.map((block) => {
			if (!block || typeof block !== "object" || (block as { type?: unknown }).type !== "image") return block;
			const tag = imageTag(block as Record<string, unknown>, m, userRefs[imageIndex++], toolCalls);
			return { type: "text", text: tag };
		});
		changed = true;
		return { ...(m as object), content: next } as unknown as AgentMessage;
	});
	return changed ? out : messages;
}

// ============================================================================
// Chunking: turn boundaries, at least `ratio` chunks, safety budget per chunk
// ============================================================================

/** Rough token estimate from character count: ceil(chars / charsPerToken).
 * charsPerToken defaults to 3: chars/4 undershoots real tokenizer counts on
 * this workload (Cyrillic prose plus JSON wrappers run ~2.4 chars/token), so
 * chunks come out far larger than estimated. For mostly-English prose 4 is
 * closer to the truth; for CJK 1.5–2. Configurable via settings. */
function approxTokensOfChars(chars: number, charsPerToken: number): number {
	return Math.ceil(chars / charsPerToken);
}

function approxChars(messages: AgentMessage[]): number {
	let chars = 0;
	for (const m of messages) {
		const content = (m as { content?: unknown }).content;
		if (typeof content === "string") {
			chars += content.length;
		} else if (Array.isArray(content)) {
			for (const block of content) {
				if (block && typeof block === "object" && "text" in block) chars += String((block as { text?: string }).text ?? "").length;
				// Non-text blocks (tool calls with their arguments, thinking, etc.)
				// are serialized into the prompt verbatim — count their whole JSON
				// size. The old +200-char assistant heuristic missed tool-call
				// arguments (commands, code, file contents), which made estimates
				// undershoot by several times and fired bogus preemptive splits.
				// Image base64 is never serialized (pi's contentText keeps text blocks
				// only) and messagesForSummary replaces images with short tags before
				// this runs. Keep a tag-sized stand-in in case one ever slips through.
				else if (block && typeof block === "object" && (block as { type?: unknown }).type === "image") chars += 64;
				else if (block && typeof block === "object") chars += JSON.stringify(block).length;
			}
		}
		if (m.role === "toolResult") chars += 500; // serialize truncates to ~2000 chars
	}
	return chars;
}

/** Split into turns (a turn = user + the following assistant/tool messages). */
function splitTurns(messages: AgentMessage[]): AgentMessage[][] {
	const turns: AgentMessage[][] = [];
	let current: AgentMessage[] = [];
	for (const m of messages) {
		if (m.role === "user" && current.length > 0) {
			turns.push(current);
			current = [];
		}
		current.push(m);
	}
	if (current.length > 0) turns.push(current);
	return turns;
}

/**
 * Safe-cut predicate: a cut BEFORE message m is allowed iff m is not a tool
 * result — a toolResult stays glued to the messages that precede it (its tool
 * call lives in the preceding assistant message). Turn boundaries (before a
 * user message) are always safe. In pi a provider tool result is never a user
 * message, so this covers the flat fallback paths too.
 */
function isSafeCutBefore(messages: AgentMessage[], index: number): boolean {
	const m = messages[index];
	if (!m) return false;
	return m.role !== "toolResult";
}

/**
 * Find the safe cut index closest to `target` (exclusive upper bound of the
 * left part). Scans outward from the target; returns undefined when nothing
 * qualifies (e.g. a single giant turn with toolResults everywhere).
 */
function nearestSafeCut(messages: AgentMessage[], target: number): number | undefined {
	const lo = 1;
	const hi = messages.length - 1;
	if (target < lo || target > hi) return undefined;
	for (let d = 0; d < messages.length; d++) {
		const up = target - d;
		if (up >= lo && isSafeCutBefore(messages, up)) return up;
		const down = target + d;
		if (down !== up && down <= hi && isSafeCutBefore(messages, down)) return down;
	}
	return undefined;
}

/**
 * C1: split a chunk exactly in two at the turn boundary closest to the middle.
 * When there are no turn boundaries (a single giant turn), fall back to the
 * nearest safe cut (never between a tool call and its tool result).
 */
function splitInto2(chunk: AgentMessage[], charsPerToken: number): [AgentMessage[], AgentMessage[]] | undefined {
	const turns = splitTurns(chunk);
	if (turns.length >= 2) {
		// Balance by size: accumulate turns up to half the total size.
		const sizes = turns.map((t) => approxTokensOfChars(approxChars(t), charsPerToken));
		const total = sizes.reduce((a, b) => a + b, 0);
		let accSize = 0;
		let cut = 1;
		for (let i = 0; i < turns.length - 1; i++) {
			accSize += sizes[i];
			if (accSize >= total / 2) {
				cut = i + 1;
				break;
			}
			cut = i + 1; // fallback: last safe boundary
		}
		if (cut <= 0 || cut >= turns.length) return undefined;
		const left = turns.slice(0, cut).flat();
		const right = turns.slice(cut).flat();
		if (left.length === 0 || right.length === 0) return undefined;
		return [left, right];
	}
	// Single-turn chunk: fall back to the nearest safe message-level cut.
	const flat = chunk;
	const cut = nearestSafeCut(flat, Math.floor(flat.length / 2));
	if (cut === undefined) return undefined;
	return [flat.slice(0, cut), flat.slice(cut)];
}

/**
 * Cut the history into chunks:
 * - at least `ratio` chunks (the formula ceil(mainCtx/sumCtx));
 * - never exceed safetyBudget tokens per chunk (the summarizer must fit it);
 * - cut only at turn boundaries (a tool result is never separated from its tool call).
 */
function chunkByTurns(
	messages: AgentMessage[],
	ratio: number,
	sumCtx: number,
	safetyBudget: number,
	previousSummary: string | undefined,
	charsPerToken: number,
	maxPromptTokens: number,
): AgentMessage[][] {
	const turns = splitTurns(messages);
	if (turns.length === 0) return [messages];
	const prevTokens = previousSummary ? approxTokensOfChars(previousSummary.length, charsPerToken) : 0;

	// Serialization budget per chunk: sumCtx − instructions − prev-summary, with
	// a safety cap, and never above the prompt cap minus its own payload — so a
	// well-formed chunk does not trip an immediate preemptive split.
	const instrReserve = 2500 + prevTokens;
	const chunkBudget = Math.max(4000, Math.min(
		safetyBudget,
		Math.floor((sumCtx - instrReserve) * 0.75),
		Math.max(4000, maxPromptTokens - instrReserve - 1500),
	));

	// Estimate turn sizes.
	const turnSizes = turns.map((t) => approxTokensOfChars(approxChars(t), charsPerToken));
	const totalTokens = turnSizes.reduce((a, b) => a + b, 0);

	// Target: spread evenly over `ratio` chunks, but never above chunkBudget.
	const targetChunk = Math.max(Math.ceil(totalTokens / ratio), 1);
	const budget = Math.min(targetChunk, chunkBudget);

	const chunks: AgentMessage[][] = [];
	let current: AgentMessage[] = [];
	let currentTokens = 0;
	for (let i = 0; i < turns.length; i++) {
		const size = turnSizes[i];
		const willExceed = current.length > 0 && currentTokens + size > budget;
		// Avoid too many tiny chunks at the end: if `ratio` chunks are already formed
		// and the remainder is small — keep filling the current chunk.
		if (willExceed) {
			chunks.push(current);
			current = [];
			currentTokens = 0;
		}
		current.push(...turns[i]);
		currentTokens += size;
	}
	if (current.length > 0) chunks.push(current);

	// Guarantee: at least `ratio` chunks. If there are enough turns — regroup them
	// (balance sizes); otherwise — split the largest chunks at user boundaries.
	if (chunks.length < ratio) {
		const balanced = rebalanceToChunks(turns, turnSizes, ratio);
		if (balanced.length > chunks.length) return balanced;
	}
	return chunks;
}

/**
 * Regroup turns into exactly `target` chunks of roughly equal size, preserving
 * order and keeping neighboring turns together (contiguous groups).
 */
function rebalanceToChunks(turns: AgentMessage[][], turnSizes: number[], target: number): AgentMessage[][] {
	if (turns.length < target) {
		// Fewer turns than the required number of chunks — cut within the flat
		// message list, but only at safe cuts (a toolResult is never separated
		// from its tool call).
		const flat = turns.flat();
		if (flat.length < target) return [flat];
		const sizes = flat.map((m) => approxTokensOfChars(approxChars([m]), 3));
		const total = sizes.reduce((a, b) => a + b, 0);
		const chunks: AgentMessage[][] = [];
		let start = 0;
		for (let g = 1; g < target; g++) {
			// Target cut: fraction g/target of the total size, measured from start.
			let seen = 0;
			let goal = start;
			while (goal < flat.length && seen < (total * g) / target) {
				seen += sizes[goal];
				goal++;
			}
			const cut = nearestSafeCut(flat, goal);
			if (cut === undefined || cut <= start || cut >= flat.length) continue; // keep this group merged
			chunks.push(flat.slice(start, cut));
			start = cut;
		}
		chunks.push(flat.slice(start));
		return chunks;
	}
	// Contiguous partition of turns into `target` size-balanced groups.
	const totalSize = turnSizes.reduce((a, b) => a + b, 0);
	const avg = totalSize / target;
	const result: AgentMessage[][] = [];
	let current: AgentMessage[] = [];
	let currentSize = 0;
	for (let i = 0; i < turns.length; i++) {
		const remainingGroups = target - result.length;
		const remainingTurns = turns.length - i;
		// If the remaining turns exactly match the empty groups — one turn per group.
		if (remainingTurns <= remainingGroups) {
			if (current.length > 0) {
				result.push(current);
				current = [];
				currentSize = 0;
			}
			result.push(turns[i]);
			continue;
		}
		current.push(...turns[i]);
		currentSize += turnSizes[i];
		if (result.length < target - 1 && currentSize >= avg) {
			result.push(current);
			current = [];
			currentSize = 0;
		}
	}
	if (current.length > 0) result.push(current);
	return result;
}

// ============================================================================
// Prompts (copies of pi's stock prompts + one system prompt)
// ============================================================================

const SYSTEM_PROMPT = `You are a context summarization assistant. Your task is to read a conversation between a user and an AI assistant, then produce a structured summary following the exact format specified.

Do NOT continue the conversation. Do NOT respond to any questions in the conversation. ONLY output the structured summary.

IMPORTANT LANGUAGE RULE: write the summary in ENGLISH regardless of the conversation language. Keep code identifiers, file paths, commands, and error messages verbatim. Translate all prose (descriptions, rationale, progress notes) into English.`;

const INITIAL_PROMPT = `The messages above are a conversation to summarize. Create a structured context checkpoint summary that another LLM will use to continue the work.

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by user]
- [Or "(none)" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, or references needed to continue]
- [Or "(none)" if not applicable]

Keep each section concise. Preserve exact file paths, function names, and error messages.

Write the summary in ENGLISH regardless of the conversation language.`;

const UPDATE_PROMPT = `Update the existing structured summary with new information. RULES:
- PRESERVE all existing information from the previous summary
- ADD new progress, decisions, and context from the new messages
- UPDATE the Progress section: move items from "In Progress" to "Done" when completed
- UPDATE "Next Steps" based on what was accomplished
- PRESERVE exact file paths, function names, and error messages
- If something is no longer relevant, you may remove it

Use this EXACT format:

## Goal
[Preserve existing goals, add new ones if the task expanded]

## Constraints & Preferences
- [Preserve existing, add new ones discovered]

## Progress
### Done
- [x] [Include previously done items AND newly completed items]

### In Progress
- [ ] [Current work - update based on progress]

### Blocked
- [Current blockers - remove if resolved]

## Key Decisions
- **[Decision]**: [Brief rationale] (preserve all previous, add new)

## Next Steps
1. [Update based on current state]

## Critical Context
- [Preserve important context, add new if needed]

Keep each section concise. Preserve exact file paths, function names, and error messages.

Write the updated summary in ENGLISH regardless of the conversation language.`;

// C2: intermediate compaction of the checkpoint itself (when the accumulated
// summary outgrows its ceiling).
const COMPRESS_PROMPT = `The checkpoint above has grown too large. Compress it into a smaller checkpoint of roughly __TARGET__ tokens.

RULES:
- MERGE duplicate and overlapping items; drop stale items that no longer matter
- KEEP: current goal(s), active constraints, unresolved blockers, exact file paths, function names, error messages, key decisions
- DROP: completed-and-verified details, obsolete attempts, verbose rationale (keep one-line conclusions)
- Do NOT invent new information

Use this EXACT format (same as the original):

## Goal
## Constraints & Preferences
## Progress (### Done / ### In Progress / ### Blocked)
## Key Decisions
## Next Steps
## Critical Context

Write the compressed checkpoint in ENGLISH.`;

// ============================================================================
// Usage aggregation
// ============================================================================

type UsageLike = { input: number; output: number; cacheRead: number; cacheWrite: number; totalTokens: number; cost: { input: number; output: number; cacheRead: number; cacheWrite: number; total: number } };

function combineUsage(parts: UsageLike[]): UsageLike | undefined {
	if (parts.length === 0) return undefined;
	const acc: UsageLike = {
		input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
	for (const p of parts) {
		acc.input += p.input ?? 0;
		acc.output += p.output ?? 0;
		acc.cacheRead += p.cacheRead ?? 0;
		acc.cacheWrite += p.cacheWrite ?? 0;
		acc.totalTokens += p.totalTokens ?? 0;
		acc.cost.input += p.cost?.input ?? 0;
		acc.cost.output += p.cost?.output ?? 0;
		acc.cost.cacheRead += p.cost?.cacheRead ?? 0;
		acc.cost.cacheWrite += p.cost?.cacheWrite ?? 0;
		acc.cost.total += p.cost?.total ?? 0;
	}
	return acc;
}
