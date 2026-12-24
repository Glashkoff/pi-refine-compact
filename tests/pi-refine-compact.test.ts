/**
 * Regression tests for the `session` summarizer mode, the virtual-model guard,
 * and the compaction cache scope.
 *
 * The addon is imported dynamically after `mock.module` stubs the two pi packages it
 * imports at runtime, so the suite runs on a bare Bun install with no dependencies.
 */
import { afterAll, expect, mock, test } from "bun:test";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const AGENT_DIR = mkdtempSync(join(tmpdir(), "pi-refine-compact-test-"));
process.env.PI_CODING_AGENT_DIR = AGENT_DIR;

// ---------------------------------------------------------------------------
// Stubs for the pi packages the addon imports at runtime (type-only imports are
// erased by the transpiler and never resolve).
// ---------------------------------------------------------------------------

let uuidCounter = 0;
/** Rows handed to SettingsList — the fake records them, so the suite can assert
 * on what the extension builds without depending on pi-tui's renderer. */
const settingsListCalls: { items: Any[]; onChange: (id: string, value: string) => void }[] = [];
const TOOL_RESULT_MAX_CHARS = 2000;

/** Mirrors pi's serializeConversation: text blocks and tool calls only;
 * thinking and image blocks are dropped; tool results are truncated to
 * 2000 chars with a marker. */
function serializeConversationStub(v: unknown): string {
	const messages = Array.isArray(v) ? (v as Any[]) : [];
	const textOf = (content: unknown): string => {
		if (typeof content === "string") {
			return content;
		}
		if (!Array.isArray(content)) {
			return "";
		}
		return content
			.filter((block: Any) => block && block.type === "text")
			.map((block: Any) => String(block.text ?? ""))
			.join("\n");
	};
	const parts: string[] = [];
	for (const message of messages) {
		if (!message || typeof message !== "object") {
			continue;
		}
		if (message.role === "user") {
			const text = textOf(message.content);
			if (text) {
				parts.push(`[User]: ${text}`);
			}
			continue;
		}
		if (message.role === "toolResult") {
			const text = textOf(message.content);
			if (!text) {
				continue;
			}
			const shown = text.length <= TOOL_RESULT_MAX_CHARS
				? text
				: `${text.slice(0, TOOL_RESULT_MAX_CHARS)}\n\n[... ${text.length - TOOL_RESULT_MAX_CHARS} more characters truncated]`;
			parts.push(`[Tool result]: ${shown}`);
			continue;
		}
		if (message.role !== "assistant") {
			continue;
		}
		if (typeof message.content === "string") {
			if (message.content) {
				parts.push(`[Assistant]: ${message.content}`);
			}
			continue;
		}
		const blocks = Array.isArray(message.content) ? message.content : [];
		const toolCalls: string[] = [];
		for (const block of blocks) {
			if (!block || block.type !== "toolCall") {
				continue;
			}
			const args = Object.entries(block.arguments ?? {})
				.map(([key, value]) => `${key}=${JSON.stringify(value)}`)
				.join(", ");
			toolCalls.push(`${block.name}(${args})`);
		}
		if (blocks.some((block: Any) => block && block.type === "text")) {
			parts.push(`[Assistant]: ${textOf(blocks)}`);
		}
		if (toolCalls.length > 0) {
			parts.push(`[Assistant tool calls]: ${toolCalls.join("; ")}`);
		}
	}
	return parts.join("\n\n");
}

mock.module("@earendil-works/pi-coding-agent", () => ({
	convertToLlm: (v: unknown) => v,
	serializeConversation: serializeConversationStub,
}));
mock.module("@earendil-works/pi-tui", () => ({
	// Layout container: mirrors pi-tui's children plumbing (the array and the
	// add/remove helpers), which the settings view relies on. No rendering.
	Container: class {
		children: Any[] = [];
		addChild(child: Any): void {
			this.children.push(child);
		}
		removeChild(child: Any): void {
			const index = this.children.indexOf(child);
			if (index !== -1) this.children.splice(index, 1);
		}
		clear(): void {
			this.children = [];
		}
		invalidate(): void {}
		render(width: number): string[] {
			return this.children.flatMap((child: Any) => child.render?.(width) ?? []);
		}
	},
	// A Text that keeps its string: enough to see a picker's title and hint line.
	Text: class {
		private text: string;
		constructor(text: string) {
			this.text = text;
		}
		invalidate(): void {}
		render(): string[] {
			return [this.text];
		}
	},
	Spacer: class {
		invalidate(): void {}
		render(): string[] {
			return [""];
		}
	},
	Input: class {},
	// A SelectList faithful to the documented API surface the extension uses:
	// items, a selection index, Enter/Esc, and one rendered line per entry. Enough
	// to drive a picker from a test without pi-tui's renderer.
	SelectList: class {
		items: Any[];
		selectedIndex = 0;
		onSelect?: (item: Any) => void;
		onCancel?: () => void;
		constructor(items: Any[], _maxVisible: number, _theme: Any) {
			this.items = items;
		}
		setSelectedIndex(index: number): void {
			this.selectedIndex = index;
		}
		getSelectedItem(): Any {
			return this.items[this.selectedIndex];
		}
		invalidate(): void {}
		render(_width: number): string[] {
			return this.items.map((item: Any, i: number) =>
				`${i === this.selectedIndex ? "› " : "  "}${item.label}${item.description ? `  ${item.description}` : ""}`);
		}
		handleInput(data: string): void {
			if (data === "\r" || data === "\n") {
				const item = this.items[this.selectedIndex];
				if (item) this.onSelect?.(item);
				return;
			}
			if (data === "\u001b") {
				this.onCancel?.();
				return;
			}
			if (data === "\u001b[B") this.selectedIndex = Math.min(this.items.length - 1, this.selectedIndex + 1);
			if (data === "\u001b[A") this.selectedIndex = Math.max(0, this.selectedIndex - 1);
		}
	},
	fuzzyFilter: () => [],
	getKeybindings: () => ({}),
	SettingsList: class {
		constructor(
			items: Any[],
			_maxVisible: number,
			_theme: Any,
			onChange: (id: string, value: string) => void,
			_onCancel: () => void,
		) {
			settingsListCalls.push({ items, onChange });
		}
		selectItem(): void {}
		handleInput(): void {}
		render(): string[] {
			return [];
		}
		invalidate(): void {}
	},
}));
// pi-ai's thinking-level helpers, mirrored verbatim from dist/models.js
// (EXTENDED_THINKING_LEVELS + getSupportedThinkingLevels + clampThinkingLevel).
// The repo carries no node_modules — pi supplies these packages at runtime — so
// the suite cannot import the real module. Keep the order/algorithm in sync with
// pi: `clampThinkingLevel` searches UP first, then down.
const EXTENDED_THINKING_LEVELS = ["off", "minimal", "low", "medium", "high", "xhigh", "max"] as const;
type AnyLevel = (typeof EXTENDED_THINKING_LEVELS)[number];

function getSupportedThinkingLevels(model: Any): AnyLevel[] {
	if (!model.reasoning) return ["off"];
	return EXTENDED_THINKING_LEVELS.filter((level) => {
		const mapped = model.thinkingLevelMap?.[level];
		if (mapped === null) return false;
		if (level === "xhigh" || level === "max") return mapped !== undefined;
		return true;
	});
}

function clampThinkingLevel(model: Any, level: string): string {
	const available = getSupportedThinkingLevels(model);
	if ((available as readonly string[]).includes(level)) return level;
	const requested = EXTENDED_THINKING_LEVELS.indexOf(level as AnyLevel);
	if (requested === -1) return available[0] ?? "off";
	for (let i = requested; i < EXTENDED_THINKING_LEVELS.length; i++) {
		const candidate = EXTENDED_THINKING_LEVELS[i] as AnyLevel;
		if (available.includes(candidate)) return candidate;
	}
	for (let i = requested - 1; i >= 0; i--) {
		const candidate = EXTENDED_THINKING_LEVELS[i] as AnyLevel;
		if (available.includes(candidate)) return candidate;
	}
	return available[0] ?? "off";
}

mock.module("@earendil-works/pi-ai", () => ({
	uuidv7: () => `test-uuid-${++uuidCounter}`,
	clampThinkingLevel,
	getSupportedThinkingLevels,
}));

type Any = any;

const extension = (await import("../extensions/pi-refine-compact.ts")).default;

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

const commands: Record<string, Any> = {};
const hooks: Record<string, Any> = {};
extension({
	registerEntryRenderer: () => {},
	registerCommand: (name: string, def: Any) => {
		commands[name] = def;
	},
	on: (event: string, handler: Any) => {
		hooks[event] = handler;
		return () => {};
	},
});

const command = commands["compact-model"];
const compactHandler = hooks["session_before_compact"];

function makeModel(provider: string, id: string, contextWindow = 8000, api = "test-api", reasoning = true) {
	return { provider, id, api, contextWindow, maxTokens: 4096, reasoning };
}

function okResponse(text = "## Goal\nRefined checkpoint") {
	return { content: [{ type: "text", text }], stopReason: "stop" };
}

interface CtxOptions {
	sessionId: string;
	model?: Any;
	available?: Any[];
	/** `ctx.thinkingLevel`: the session's current effective thinking level. */
	thinkingLevel?: string;
}

function makeCtx(opts: CtxOptions) {
	const notifications: { message: string; level: string }[] = [];
	const completeCalls: { modelRef: string; options?: Any; context?: Any }[] = [];
	/** Which modelRegistry entry point each summarizer request went through.
	 *  Only `streamSimple` maps `reasoning` to the provider's reasoning effort;
	 *  `complete` (ApiStreamOptions) drops it. */
	const entryPointCalls: string[] = [];
	const ctx: Any = {
		ui: {
			notify: (message: string, level: string) => {
				notifications.push({ message, level });
			},
			select: async () => undefined,
		},
		modelRegistry: {
			getAvailable: () => opts.available ?? [],
			find: (p: string, id: string) =>
				(opts.available ?? []).find((m: Any) => m.provider === p && m.id === id),
			complete: async (model: Any, _context: Any, options: Any) => {
				entryPointCalls.push("complete");
				completeCalls.push({ modelRef: `${model.provider}/${model.id}`, options, context: _context });
				return okResponse();
			},
			streamSimple: (model: Any, _context: Any, options: Any) => ({
				result: async () => {
					entryPointCalls.push("streamSimple");
					completeCalls.push({ modelRef: `${model.provider}/${model.id}`, options, context: _context });
					return okResponse();
				},
			}),
		},
		model: opts.model,
		thinkingLevel: opts.thinkingLevel,
		sessionManager: { getSessionId: () => opts.sessionId },
	};
	return { ctx, notifications, completeCalls, entryPointCalls };
}

function turns(count: number, seed: string): Any[] {
	const out: Any[] = [];
	for (let i = 0; i < count; i++) {
		out.push({ role: "user", content: `${seed} q${i} ${"x".repeat(60)}` });
		out.push({ role: "assistant", content: `${seed} a${i} ${"y".repeat(60)}` });
	}
	return out;
}

function makeEvent(messages: Any[], previousSummary?: string) {
	return {
		preparation: {
			messagesToSummarize: messages,
			turnPrefixMessages: [],
			tokensBefore: 1234,
			firstKeptEntryId: "keep-1",
			previousSummary,
			fileOps: { read: [], edited: [], written: [] },
			settings: { reserveTokens: 1024 },
		},
		customInstructions: undefined,
		signal: undefined,
		reason: "manual",
		willRetry: false,
	};
}

const SETTINGS_FILE = join(AGENT_DIR, "pi-refine-compact-settings.json");

function writeRawSettings(value: unknown): void {
	writeFileSync(SETTINGS_FILE, `${JSON.stringify(value, null, 2)}\n`, "utf-8");
}

function readRawSettings(): Any | undefined {
	return existsSync(SETTINGS_FILE) ? JSON.parse(readFileSync(SETTINGS_FILE, "utf-8")) : undefined;
}

afterAll(() => rmSync(AGENT_DIR, { recursive: true, force: true }));

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

test("registers the compact-model command and the session_before_compact hook", () => {
	expect(typeof command?.handler).toBe("function");
	expect(typeof compactHandler).toBe("function");
});

// ---------------------------------------------------------------------------
// The summarizer entry point
// ---------------------------------------------------------------------------

test("summarizer requests go through streamSimple, the only entry point that maps reasoning", async () => {
	// modelRegistry.complete is typed over ApiStreamOptions and runs
	// runtime.stream -> provider.stream, which never reads options.reasoning.
	// Only streamSimple (SimpleStreamOptions) turns reasoning into the
	// provider's reasoning effort. Calling complete sends every compaction
	// without a thinking level even though options.reasoning was passed.
	const model = { ...makeModel("prov", "entry-model", 16000), thinkingLevelMap: { off: null } };
	writeRawSettings({ model: "session" });
	const { ctx, entryPointCalls, completeCalls } = makeCtx({
		sessionId: "entry-point",
		model,
		available: [model],
		thinkingLevel: "high",
	});

	const result = await compactHandler(makeEvent(turns(4, "entry")), ctx);

	expect(result?.compaction).toBeDefined();
	expect(entryPointCalls.length).toBeGreaterThan(0);
	expect(entryPointCalls.every((name) => name === "streamSimple")).toBe(true);
	expect(completeCalls.every((c) => c.options?.reasoning === "high")).toBe(true);
});

// ---------------------------------------------------------------------------
// Backwards compatibility
// ---------------------------------------------------------------------------

test("settings.model null defers to stock; an explicit provider/id refines with that model", async () => {
	writeRawSettings({ model: null });
	const native = makeCtx({ sessionId: "s-native", model: makeModel("main", "model") });
	const nativeResult = await compactHandler(makeEvent(turns(3, "native")), native.ctx);
	expect(nativeResult).toBeUndefined();
	expect(native.completeCalls.length).toBe(0);
	expect(native.notifications.some((n) => n.message.includes("chunks ×"))).toBe(false);

	writeRawSettings({ model: "prov/summarizer" });
	const fixed = makeCtx({
		sessionId: "s-fixed",
		model: makeModel("prov", "session-model", 16000),
		available: [makeModel("prov", "summarizer", 8000)],
	});
	const fixedResult = await compactHandler(makeEvent(turns(4, "fixed")), fixed.ctx);
	expect(fixed.completeCalls.length).toBeGreaterThan(0);
	expect(fixed.completeCalls.every((c) => c.modelRef === "prov/summarizer")).toBe(true);
	expect(fixedResult.compaction.details.refineCompactModel).toBe("prov/summarizer");
});

// ---------------------------------------------------------------------------
// Session mode
// ---------------------------------------------------------------------------

test("settings.model 'session' refines with the captured session model", async () => {
	const sessionModel = makeModel("anthropic", "claude-haiku");
	writeRawSettings({ model: "session" });
	const { ctx, completeCalls } = makeCtx({ sessionId: "s-session-a", model: sessionModel });

	const result = await compactHandler(makeEvent(turns(4, "sessA")), ctx);

	expect(completeCalls.length).toBeGreaterThan(0);
	expect(completeCalls.every((c) => c.modelRef === "anthropic/claude-haiku")).toBe(true);
	expect(result.compaction.details.refineCompactModel).toBe("anthropic/claude-haiku");
	expect(result.compaction.summary.startsWith("> Checkpoint ")).toBe(true);
	// The marker is a static setting: it never rewrites the active model or the file.
	expect(ctx.model).toBe(sessionModel);
	expect(readRawSettings()).toEqual({ model: "session" });
});

test("session mode with no chat model falls back to native with one info line", async () => {
	writeRawSettings({ model: "session" });
	const { ctx, notifications, completeCalls } = makeCtx({ sessionId: "s-session-empty" });

	const result = await compactHandler(makeEvent(turns(3, "empty")), ctx);

	expect(result).toBeUndefined();
	expect(completeCalls.length).toBe(0);
	const info = notifications.filter((n) => n.level === "info" && n.message.includes("no model"));
	expect(info.length).toBe(1);
	// No nag: the fallback is the mode's natural empty case, not a warning.
	expect(notifications.some((n) => n.level === "warning")).toBe(false);
});

test("a virtual session model warns and defers to stock compaction", async () => {
	const virtual = makeModel("pi", "router", 200000, "pi-virtual");
	writeRawSettings({ model: "session" });
	const { ctx, notifications, completeCalls } = makeCtx({
		sessionId: "s-session-virtual",
		model: virtual,
	});

	const result = await compactHandler(makeEvent(turns(3, "virtual")), ctx);

	expect(result).toBeUndefined();
	expect(completeCalls.length).toBe(0);
	expect(notifications.some((n) => n.level === "warning" && n.message.includes("pi-virtual") === false && n.message.includes("virtual (router) model"))).toBe(true);
});

test("a virtual model saved as an explicit ref warns and defers to stock too", async () => {
	writeRawSettings({ model: "pi/router" });
	const { ctx, notifications, completeCalls } = makeCtx({
		sessionId: "s-ref-virtual",
		model: makeModel("prov", "main", 16000),
		available: [makeModel("pi", "router", 200000, "pi-virtual")],
	});

	const result = await compactHandler(makeEvent(turns(3, "refvirtual")), ctx);

	expect(result).toBeUndefined();
	expect(completeCalls.length).toBe(0);
	expect(notifications.some((n) => n.level === "warning" && n.message.includes("virtual (router) model"))).toBe(true);
});

// ---------------------------------------------------------------------------
// Cache scope
// ---------------------------------------------------------------------------

test("the chunk cache is isolated by session, resolved model, and budgets", async () => {
	const model = makeModel("prov", "cache-model", 16000);
	const messages = () => turns(6, "cache");

	writeRawSettings({ model: "session" });

	// Same session + model + budgets: the second run reuses the first run's chunks.
	const first = makeCtx({ sessionId: "cache-same", model });
	await compactHandler(makeEvent(messages()), first.ctx);
	expect(first.completeCalls.length).toBeGreaterThan(0);

	const second = makeCtx({ sessionId: "cache-same", model });
	const secondResult = await compactHandler(makeEvent(messages()), second.ctx);
	expect(second.completeCalls.length).toBe(0);
	expect(secondResult.compaction.details.cacheHits).toBeGreaterThan(0);

	// Same content, different session id: recomputed.
	const otherSession = makeCtx({ sessionId: "cache-other", model });
	await compactHandler(makeEvent(messages()), otherSession.ctx);
	expect(otherSession.completeCalls.length).toBeGreaterThan(0);

	// Same session, different resolved summarizer: recomputed.
	const otherModel = makeCtx({ sessionId: "cache-same", model: makeModel("prov", "cache-model-2", 16000) });
	await compactHandler(makeEvent(messages()), otherModel.ctx);
	expect(otherModel.completeCalls.length).toBeGreaterThan(0);

	// Same session and model, different derived budgets: recomputed.
	writeRawSettings({ model: "session", maxPromptTokens: 4096 });
	const otherBudget = makeCtx({ sessionId: "cache-same", model });
	await compactHandler(makeEvent(messages()), otherBudget.ctx);
	expect(otherBudget.completeCalls.length).toBeGreaterThan(0);
});

// ---------------------------------------------------------------------------
// Thinking level: explicit, validated, budgeted
// ---------------------------------------------------------------------------

test("thinking is inherit by default; an explicit level is clamped to what the model declares", async () => {
	// Muse-spark shape: thinking model whose map excludes "off" (null).
	const model = { ...makeModel("prov", "think-model", 16000), thinkingLevelMap: { off: null } };

	// Absent setting = inherit, and pi's rule for summarization is to send the
	// session's current effective thinking level — exactly what stock compaction does.
	writeRawSettings({ model: "session" });
	const inherited = makeCtx({ sessionId: "think-absent", model, thinkingLevel: "medium" });
	await compactHandler(makeEvent(turns(4, "absent")), inherited.ctx);
	expect(inherited.completeCalls.length).toBeGreaterThan(0);
	expect(inherited.completeCalls.every((c: Any) => c.options?.reasoning === "medium")).toBe(true);
	expect(inherited.notifications.some((n) => n.level === "warning")).toBe(false);

	// Inherit on a session that runs no thinking level: nothing to send.
	const inheritedOff = makeCtx({ sessionId: "think-absent-off", model, thinkingLevel: "off" });
	await compactHandler(makeEvent(turns(4, "absent-off")), inheritedOff.ctx);
	// `every` on an empty list is true, so require that a request was actually made.
	expect(inheritedOff.completeCalls.length).toBeGreaterThan(0);
	expect(inheritedOff.completeCalls.every((c: Any) => !("reasoning" in (c.options ?? {})))).toBe(true);
	expect(inheritedOff.notifications.some((n) => n.level === "warning")).toBe(false);

	// "none" is the explicit opposite: send no level even though the session has one,
	// so the provider's own default applies.
	writeRawSettings({ model: "session", reasoning: "none" });
	const none = makeCtx({ sessionId: "think-none", model, thinkingLevel: "medium" });
	await compactHandler(makeEvent(turns(4, "none")), none.ctx);
	expect(none.completeCalls.length).toBeGreaterThan(0);
	expect(none.completeCalls.every((c: Any) => !("reasoning" in (c.options ?? {})))).toBe(true);
	expect(none.notifications.some((n) => n.level === "warning")).toBe(false);

	// A level the session uses but the summarizer cannot run is clamped, and the
	// warning says the level came from the session (change it with /thinking).
	writeRawSettings({ model: "session" });
	const inheritedHigh = makeCtx({ sessionId: "think-absent-xhigh", model, thinkingLevel: "xhigh" });
	await compactHandler(makeEvent(turns(4, "absent-xhigh")), inheritedHigh.ctx);
	expect(inheritedHigh.completeCalls.length).toBeGreaterThan(0);
	expect(inheritedHigh.completeCalls.every((c: Any) => c.options?.reasoning === "high")).toBe(true);
	expect(inheritedHigh.notifications.some((n) => n.level === "warning"
		&& n.message.includes('thinking "xhigh" (inherited from the session')
		&& n.message.includes('using "high"'))).toBe(true);

	// An explicit level is forwarded as-is (case-insensitive on read).
	writeRawSettings({ model: "session", reasoning: "Medium" });
	const medium = makeCtx({ sessionId: "think-medium", model });
	await compactHandler(makeEvent(turns(4, "medium")), medium.ctx);
	expect(medium.completeCalls.every((c: Any) => c.options?.reasoning === "medium")).toBe(true);

	// "off" and null both mean inherit: no level is sent, and no warning is raised.
	writeRawSettings({ model: "session", reasoning: "off" });
	const off = makeCtx({ sessionId: "think-off", model });
	await compactHandler(makeEvent(turns(4, "off")), off.ctx);
	expect(off.completeCalls.every((c: Any) => !("reasoning" in (c.options ?? {})))).toBe(true);
	expect(off.notifications.some((n) => n.message.includes("reasoning"))).toBe(false);

	// Beyond this model's range (xhigh needs an explicit map): clamped, loudly.
	writeRawSettings({ model: "session", reasoning: "xhigh" });
	const xhigh = makeCtx({ sessionId: "think-xhigh", model });
	await compactHandler(makeEvent(turns(4, "xhigh")), xhigh.ctx);
	expect(xhigh.completeCalls.every((c: Any) => c.options?.reasoning === "high")).toBe(true);
	expect(xhigh.notifications.some((n) => n.level === "warning" && n.message.includes('using "high"'))).toBe(true);

	// Non-thinking model: an explicit level clamps to "off", so the option is omitted.
	const plain = { ...makeModel("prov", "plain-model", 16000), reasoning: false };
	writeRawSettings({ model: "session", reasoning: "low" });
	const plainCtx = makeCtx({ sessionId: "think-plain", model: plain });
	await compactHandler(makeEvent(turns(4, "plain")), plainCtx.ctx);
	expect(plainCtx.completeCalls.every((c: Any) => !("reasoning" in (c.options ?? {})))).toBe(true);
	expect(plainCtx.notifications.some((n) => n.level === "warning" && n.message.includes('using "no level"'))).toBe(true);

	// A level name this build does not know is kept on read (the list belongs to
	// pi and the provider, not to us) and settled at compaction time instead: the
	// mock knows no "ultra", so it falls back to the model's first level, loudly.
	writeRawSettings({ model: "session", reasoning: "ultra" });
	const junk = makeCtx({ sessionId: "think-junk", model });
	await compactHandler(makeEvent(turns(4, "junk")), junk.ctx);
	expect(junk.notifications.some((n) => n.level === "warning" && n.message.includes('thinking "ultra"'))).toBe(true);
	// Only levels the model actually declares are ever sent.
	expect(junk.completeCalls.every((c: Any) => c.options?.reasoning === "minimal" || c.options?.reasoning === undefined)).toBe(true);
});

test("requested maxTokens covers the visible budget plus thinking headroom", async () => {
	// Small model: 0.8 x reserve(1024) = 819 -> floor 2048 visible;
	// hard ceiling max(512, 8000 - 4000 - 1000) = 3000 wins over 2048 + 8192.
	const small = makeModel("prov", "small-model", 8000);
	small.maxTokens = 4096;
	writeRawSettings({ model: "session" });
	const smallCtx = makeCtx({ sessionId: "think-cap-small", model: small });
	await compactHandler(makeEvent(turns(4, "capsmall")), smallCtx.ctx);
	expect(smallCtx.completeCalls.length).toBeGreaterThan(0);
	expect(smallCtx.completeCalls.every((c: Any) => c.options?.maxTokens === 3000)).toBe(true);

	// Large model: visible 0.8 x 16384 = 13107 plus headroom 8192, under headroom and model caps.
	const big = { provider: "prov", id: "big-model", api: "test-api", contextWindow: 1048576, maxTokens: 131072, reasoning: true };
	const bigEvent = makeEvent(turns(4, "capbig"));
	bigEvent.preparation.settings = { reserveTokens: 16384 };
	writeRawSettings({ model: "session" });
	const bigCtx = makeCtx({ sessionId: "think-cap-big", model: big });
	await compactHandler(bigEvent, bigCtx.ctx);
	expect(bigCtx.completeCalls.length).toBeGreaterThan(0);
	expect(bigCtx.completeCalls.every((c: Any) => c.options?.maxTokens === 13107 + 8192)).toBe(true);
});

test("the thinking headroom follows the level, and a setting overrides it", async () => {
	const big = { provider: "prov", id: "big-model", api: "test-api", contextWindow: 1048576, maxTokens: 131072, reasoning: true };
	const run = async (settings: Any, sessionId: string) => {
		writeRawSettings({ model: "session", ...settings });
		const event = makeEvent(turns(4, `hr-${sessionId}`));
		event.preparation.settings = { reserveTokens: 16384 };
		const { ctx, completeCalls, notifications } = makeCtx({ sessionId, model: big });
		await compactHandler(event, ctx);
		return { maxTokens: completeCalls[0]?.options?.maxTokens, notifications };
	};
	const visible = 13107; // 0.8 x reserveTokens(16384)

	// No level sent: the inherit basis (8192) keeps covering an unknown default.
	expect((await run({}, "hr-inherit")).maxTokens).toBe(visible + 8192);
	// high: pi's own estimate for the level (16384).
	expect((await run({ reasoning: "high" }, "hr-high")).maxTokens).toBe(visible + 16384);
	// xhigh needs an explicit level map: clamped down to high, and the allowance
	// follows the level actually sent, not the one that was asked for.
	expect((await run({ reasoning: "xhigh" }, "hr-xhigh")).maxTokens).toBe(visible + 16384);
	// An explicit reserve overrides the level's default, with no floor applied.
	expect((await run({ reasoning: "low", thinkingHeadroom: { low: 4096 } }, "hr-set")).maxTokens).toBe(visible + 4096);
	expect((await run({ reasoning: "low", thinkingHeadroom: { low: 0 } }, "hr-zero")).maxTokens).toBe(visible);
	// The reserve belongs to the level that is sent: a clamped level brings its own
	// number, not the number tuned for the level the model cannot run.
	expect((await run({ reasoning: "xhigh", thinkingHeadroom: { xhigh: 4096, high: 2048 } }, "hr-clamped")).maxTokens)
		.toBe(visible + 2048);
	// A single number is the old shape: it binds to the stored level. With no level
	// stored there is nothing to bind to, so it is ignored (and said so on read).
	expect((await run({ reasoning: "low", thinkingHeadroom: 4096 }, "hr-legacy")).maxTokens).toBe(visible + 4096);
	const orphan = await run({ thinkingHeadroom: 4096 }, "hr-orphan");
	expect(orphan.maxTokens).toBe(visible + 8192);
	expect(orphan.notifications.some((n) => n.message.includes("a single number now belongs to one level"))).toBe(true);
});

test("a stored level the chosen model cannot run is flagged where the model is picked", async () => {
	const theme = { fg: (_color: string, text: string) => text };
	const model = makeModel("prov", "plain-levels", 64000); // no xhigh/max map
	writeRawSettings({ model: "session", reasoning: "xhigh" });
	const { ctx, notifications } = makeCtx({ sessionId: "undeclared-level", model, available: [model] });
	(ctx as Any).mode = "tui";
	(ctx.ui as Any).custom = async (factory: Any) => {
		factory({}, theme, {}, () => {});
		return undefined;
	};
	await command.handler("", ctx);

	const items = () => settingsListCalls.at(-1)!.items;
	const row = (id: string) => items().find((i: Any) => i.id === id);
	// The stored level stays visible and selectable, and the row says what the model's
	// definition declares instead of leaving the substitution to the description.
	expect(row("thinkingHeadroom").label).toBe("Thinking room (xhigh)");
	expect(row("thinking").currentValue).toBe("xhigh · not declared");
	// The picker keeps the undeclared level, so the row can still show the selection.
	expect(row("thinking").values).toBeUndefined();

	// Choosing a model whose definition omits the stored level says so immediately.
	settingsListCalls.at(-1)!.onChange("model", "prov/plain-levels   [64k ctx]");
	expect(notifications.some((n) => n.message.includes('thinking "xhigh" isn\'t declared in prov/plain-levels\'s model definition'))).toBe(true);
	// The file keeps the choice: switching back must not require picking again.
	expect(readRawSettings()).toMatchObject({ model: "prov/plain-levels", reasoning: "xhigh" });

	// Under inherit the level comes from the session, so that is where the warning
	// points — and it still fires when the model is picked.
	writeRawSettings({ model: "session" });
	const inheritedCtx = makeCtx({ sessionId: "undeclared-inherited", model, available: [model], thinkingLevel: "xhigh" });
	(inheritedCtx.ctx as Any).mode = "tui";
	(inheritedCtx.ctx.ui as Any).custom = async (factory: Any) => {
		factory({}, theme, {}, () => {});
		return undefined;
	};
	await command.handler("", inheritedCtx.ctx);
	expect(settingsListCalls.at(-1)!.items.find((i: Any) => i.id === "thinkingHeadroom").label)
		.toBe("Thinking room (xhigh)");
	// Only the change itself may speak: a warning emitted earlier would satisfy a
	// bare `some`, so count what the action adds.
	const before = inheritedCtx.notifications.length;
	settingsListCalls.at(-1)!.onChange("model", "prov/plain-levels   [64k ctx]");
	const added = inheritedCtx.notifications.slice(before);
	// Exactly two lines: the usual confirmation and the substitution warning.
	expect(added).toHaveLength(2);
	expect(added[0]!.message).toBe("Summarization will be performed by prov/plain-levels");
	expect(added[1]!.message).toContain('thinking "xhigh" is inherited from the session');
	expect(added[1]!.message).toContain("change it with /thinking");
	// Inheriting means the level is not ours to store: the file gets the model only.
	expect(readRawSettings()).toEqual({ model: "prov/plain-levels" });
});

test("an explicit maxOutputTokens keeps no thinking headroom, and says so", async () => {
	const big = { provider: "prov", id: "big-model", api: "test-api", contextWindow: 1048576, maxTokens: 131072, reasoning: true };
	writeRawSettings({ model: "session", reasoning: "low", maxOutputTokens: 8192 });
	const event = makeEvent(turns(4, "explicit-cap"));
	event.preparation.settings = { reserveTokens: 16384 };
	const { ctx, completeCalls, notifications } = makeCtx({ sessionId: "explicit-cap", model: big });

	await compactHandler(event, ctx);

	expect(completeCalls.length).toBeGreaterThan(0);
	expect(completeCalls.every((c: Any) => c.options?.maxTokens === 8192)).toBe(true);
	expect(notifications.some((n) => n.level === "warning" && n.message.includes("used as-is"))).toBe(true);
});

test("details.budgets reports the visible budget, the headroom and the level", async () => {
	const big = { provider: "prov", id: "big-model", api: "test-api", contextWindow: 1048576, maxTokens: 131072, reasoning: true };
	const run = async (settings: Any, sessionId: string) => {
		writeRawSettings({ model: "session", ...settings });
		const event = makeEvent(turns(4, `budget-${sessionId}`));
		event.preparation.settings = { reserveTokens: 16384 };
		const { ctx } = makeCtx({ sessionId: `budget-${sessionId}`, model: big });
		const result = await compactHandler(event, ctx);
		return result.compaction.details.budgets;
	};

	expect(await run({ reasoning: "medium" }, "medium")).toMatchObject({
		maxOutputTokens: 13107 + 8192,
		visibleOutputTokens: 13107,
		thinkingHeadroom: 8192,
		reasoning: "medium",
		// The summary ceiling is a fraction of what the model can WRITE, so the
		// thinking allowance must not raise it: 0.6 x 13107, at every level.
		summaryCeilingTokens: 7864,
	});
	// high carries 16384 thinking tokens, but they are not text: the ceiling
	// stays 7864 instead of growing to 0.6 x (13107 + 16384) = 17695.
	const high = await run({ reasoning: "high" }, "high");
	expect(high.maxOutputTokens).toBe(13107 + 16384);
	expect(high.visibleOutputTokens).toBe(13107);
	expect(high.summaryCeilingTokens).toBe(7864);
	// An explicit reply cap has no headroom, so visible and request caps agree.
	const explicit = await run({ reasoning: "high", maxOutputTokens: 8192 }, "explicit");
	expect(explicit.maxOutputTokens).toBe(8192);
	expect(explicit.summaryCeilingTokens).toBe(4915); // floor(0.6 x 8192)
});

// ---------------------------------------------------------------------------
// /compact-model settings list
// ---------------------------------------------------------------------------

test("/compact-model opens a settings list: model, thinking and budget provenance", async () => {
	const theme = { fg: (_color: string, text: string) => text };
	const summarizer = makeModel("prov", "summarizer-model", 64000);
	writeRawSettings({ model: "session" });

	// Session mode resolves to the chat's model — here the same 64k entry, so the
	// auto prompt cap saturates at 32000 and the ceiling follows from it.
	const { ctx, notifications } = makeCtx({ sessionId: "ui-rows", model: summarizer, available: [summarizer] });
	(ctx as Any).mode = "tui";
	(ctx.ui as Any).custom = async (factory: Any) => {
		factory({}, theme, {}, () => {});
		return undefined;
	};

	await command.handler("", ctx);

	let call = settingsListCalls.at(-1);
	expect(call).toBeDefined();
	const items = call!.items;
	expect(items.map((i: Any) => i.id)).toEqual([
		"model",
		"thinking",
		"thinkingHeadroom",
		"replyCap",
		"promptCap",
		"ceiling",
		"charsPerToken",
	]);

	// Session mode + a 64k summarizer: the auto prompt cap saturates at 32000.
	const byId = (id: string) => items.find((i: Any) => i.id === id);
	expect(byId("model").currentValue).toBe("session — follow the chat's model (current: prov/summarizer-model)  ← current summarizer");
	expect(byId("promptCap").currentValue).toBe("auto · 32k");
	expect(byId("ceiling").currentValue).toBe("auto · 16k");
	// The number exists only at compaction time (pi's reserve enters it), so the row
	// says where it comes from instead of showing a fabricated figure.
	expect(byId("replyCap").currentValue).toBe("auto · at compaction");
	expect(byId("charsPerToken").currentValue).toBe("3 (default)");

	// Thinking starts at inherit (follow pi: the session's effective level) and
	// offers "none" plus only the levels the model declares — xhigh/max need an
	// explicit thinkingLevelMap entry.
	expect(byId("thinking").currentValue).toBe("inherit · no level");
	// The row opens a picker; `values` (cycle-on-Enter) is gone with it.
	expect(byId("thinking").values).toBeUndefined();
	expect(typeof byId("thinking").submenu).toBe("function");

	// Changing a row persists it; "inherit" removes the key instead of storing it.
	call!.onChange("thinking", "low");
	expect(readRawSettings()).toEqual({ model: "session", reasoning: "low" });
	expect(notifications.some((n) => n.message.includes("Thinking level: low"))).toBe(true);

	// "none" means "send no level at all" and is stored, unlike inherit.
	call = settingsListCalls.at(-1)!;
	call.onChange("thinking", "none");
	expect(readRawSettings()).toEqual({ model: "session", reasoning: "none" });
	expect(notifications.some((n) => n.message.includes('Thinking level: none (no level is sent'))).toBe(true);

	settingsListCalls.at(-1)!.onChange("thinking", "inherit");
	expect(readRawSettings()).toEqual({ model: "session" });

	// The Model row maps its display string back to a saved ref.
	const modelRow = settingsListCalls.at(-1)!.items.find((i: Any) => i.id === "model");
	expect(modelRow.currentValue).toContain("session");

	// Choosing a model in the submenu must persist it: SettingsList hands the
	// selection back as the label it stored, not as a ref.
	const catalogLabel = "prov/summarizer-model   [64k ctx]";
	// The label the submenu would return for that catalog entry.
	settingsListCalls.at(-1)!.onChange("model", catalogLabel);
	expect(readRawSettings()).toMatchObject({ model: "prov/summarizer-model" });
	// And the rebuilt row reflects the saved ref instead of snapping back.
	expect(settingsListCalls.at(-1)!.items.find((i: Any) => i.id === "model").currentValue)
		.toBe("prov/summarizer-model   [64k ctx]  ← current summarizer");
});

test("budget rows are editable: a number is stored, auto clears it, junk is refused", async () => {
	const theme = { fg: (_color: string, text: string) => text };
	const summarizer = makeModel("prov", "edit-model", 64000);
	writeRawSettings({ model: "session" });
	const { ctx } = makeCtx({ sessionId: "edit-rows", model: summarizer, available: [summarizer] });
	(ctx as Any).mode = "tui";
	(ctx.ui as Any).custom = async (factory: Any) => {
		factory({}, theme, {}, () => {});
		return undefined;
	};
	await command.handler("", ctx);

	const row = (id: string) => settingsListCalls.at(-1)!.items.find((i: Any) => i.id === id);
	const change = (id: string, value: string) => settingsListCalls.at(-1)!.onChange(id, value);

	// An explicit number is stored and shown as itself.
	change("promptCap", "4096");
	expect(readRawSettings()).toMatchObject({ model: "session", maxPromptTokens: 4096 });
	expect(row("promptCap").currentValue).toBe("4096");

	// "auto" clears the override; the row falls back to the derived value (64k window).
	change("promptCap", "auto");
	expect(readRawSettings()).toEqual({ model: "session" });
	expect(row("promptCap").currentValue).toBe("auto · 32k");

	// Negative and non-numeric input never reaches the file.
	change("promptCap", "-3");
	change("promptCap", "abc");
	expect(readRawSettings()).toEqual({ model: "session" });

	// chars-per-token is a ratio, not an integer, and thinking room accepts 0.
	change("charsPerToken", "3.5");
	expect(readRawSettings()).toMatchObject({ charsPerToken: 3.5 });
	// With inherit and no session level known, nothing is sent: the reserve lands in
	// the "inherit" slot, and the row is titled with the no-level case (not "none",
	// which is a different intent).
	change("thinkingHeadroom", "0");
	expect(readRawSettings()).toMatchObject({ charsPerToken: 3.5, thinkingHeadroom: { inherit: 0 } });
	expect(row("thinkingHeadroom").label).toBe("Thinking room (no level)");
	// "none" is an explicit choice and is written as itself; it sends nothing, so it
	// edits the same no-level slot.
	change("thinking", "none");
	expect(readRawSettings()).toMatchObject({ reasoning: "none", thinkingHeadroom: { inherit: 0 } });
	expect(row("thinkingHeadroom").label).toBe("Thinking room (no level)");
	// A level the model offers gives the row its own key, and "auto" clears only it.
	change("thinking", "high");
	expect(row("thinkingHeadroom").label).toBe("Thinking room (high)");
	change("thinkingHeadroom", "12000");
	expect(readRawSettings()).toMatchObject({ reasoning: "high", thinkingHeadroom: { inherit: 0, high: 12000 } });
	expect(row("thinkingHeadroom").currentValue).toBe("12000");
	change("thinkingHeadroom", "auto");
	expect(readRawSettings()).toMatchObject({ reasoning: "high", thinkingHeadroom: { inherit: 0 } });
	expect(row("thinkingHeadroom").currentValue).toBe("auto · 16.4k");
});

test("the chunk cache is scoped by the thinking level too", async () => {
	const model = makeModel("prov", "reason-cache-model", 16000);
	const messages = () => turns(6, "reas");
	const run = async (reasoning?: string) => {
		writeRawSettings(reasoning ? { model: "session", reasoning } : { model: "session" });
		// Same session id, model and budgets on every run — only the level differs.
		const { ctx, completeCalls } = makeCtx({ sessionId: "cache-reasoning", model });
		const result = await compactHandler(makeEvent(messages()), ctx);
		return { calls: completeCalls.length, cacheHits: result.compaction.details.cacheHits };
	};

	expect((await run("low")).calls).toBeGreaterThan(0);
	// Identical scope: the second run is served from the cache.
	const cached = await run("low");
	expect(cached.calls).toBe(0);
	expect(cached.cacheHits).toBeGreaterThan(0);
	// A different level is a different scope: recomputed, not reused.
	expect((await run("medium")).calls).toBeGreaterThan(0);
});

test("picking a model writes the intent, never an inherit key", async () => {
	// Absent means "inherit" (follow the session); writing that back would
	// materialize a key the user never chose, on the most common action.
	writeRawSettings({ model: "session" });
	const available = [makeModel("prov", "summarizer", 8000)];
	const { ctx } = makeCtx({ sessionId: "write-inherit", model: makeModel("chat", "main"), available });
	(ctx.ui as Any).select = async (_title: string, items: string[]) =>
		items.find((item: string) => item.startsWith("prov/summarizer"));

	await command.handler("", ctx);
	expect(readRawSettings()).toEqual({ model: "prov/summarizer" });

	// "off" is the old spelling of "send nothing"; it survives as the explicit
	// `none` intent, because the user did choose it.
	writeRawSettings({ model: "session", reasoning: "off" });
	await command.handler("", ctx);
	expect(readRawSettings()).toEqual({ model: "prov/summarizer", reasoning: "none" });
});

test("details.budgets records the level that was sent and where it came from", async () => {
	const model = makeModel("prov", "details-model", 16000);
	const run = async (settings: Any, sessionId: string) => {
		writeRawSettings({ model: "session", ...settings });
		const { ctx } = makeCtx({ sessionId: `src-${sessionId}`, model, thinkingLevel: "medium" });
		const result = await compactHandler(makeEvent(turns(4, `src-${sessionId}`)), ctx);
		return result.compaction.details.budgets as Any;
	};

	// inherit: the session's level, reported as such.
	const inherited = await run({}, "inherit");
	expect(inherited.reasoning).toBe("medium");
	expect(inherited.reasoningSource).toBe("session");

	// none: nothing was sent, and the entry says so instead of claiming "inherit".
	const none = await run({ reasoning: "none" }, "none");
	expect(none.reasoning).toBe("none");
	expect(none.reasoningSource).toBe("none");

	// A fixed level is reported with its origin in the settings.
	const fixed = await run({ reasoning: "low" }, "fixed");
	expect(fixed.reasoning).toBe("low");
	expect(fixed.reasoningSource).toBe("settings");
});

test("under inherit the reserve row edits the session's level", async () => {
	const theme = { fg: (_color: string, text: string) => text };
	const model = makeModel("prov", "inherit-rows", 64000);
	writeRawSettings({ model: "session" });
	const { ctx } = makeCtx({ sessionId: "inherit-rows", model, available: [model], thinkingLevel: "medium" });
	(ctx as Any).mode = "tui";
	(ctx.ui as Any).custom = async (factory: Any) => {
		factory({}, theme, {}, () => {});
		return undefined;
	};
	await command.handler("", ctx);

	const row = () => settingsListCalls.at(-1)!.items.find((i: Any) => i.id === "thinkingHeadroom");
	expect(row()!.label).toBe("Thinking room (medium)");
	// The literal, not a re-derivation of formatK: a formatting change must break this.
	expect(row()!.currentValue).toBe("auto · 8.2k");

	// The value is written under the level that will actually be sent.
	settingsListCalls.at(-1)!.onChange("thinkingHeadroom", "9000");
	expect(readRawSettings()).toMatchObject({ thinkingHeadroom: { medium: 9000 } });
	expect(row()!.currentValue).toBe("9000");
});

test("the thinking picker marks the current level and hands back the intent, not the label", async () => {
	const theme = { fg: (_color: string, text: string) => text };
	const model = makeModel("prov", "picker-model", 64000);
	writeRawSettings({ model: "session", reasoning: "low" });
	const { ctx } = makeCtx({ sessionId: "picker-rows", model, available: [model], thinkingLevel: "medium" });
	(ctx as Any).mode = "tui";
	(ctx.ui as Any).custom = async (factory: Any) => {
		factory({}, theme, {}, () => {});
		return undefined;
	};
	await command.handler("", ctx);

	const row = settingsListCalls.at(-1)!.items.find((i: Any) => i.id === "thinking");
	// A picker, not a cycle-on-Enter list.
	expect(row.values).toBeUndefined();
	expect(row.currentValue).toBe("low");

	let picked: string | undefined = "unset";
	const picker = row.submenu(row.currentValue, (value?: string) => { picked = value; });
	const screen = picker.render(100).join("\n");
	// Every intent is present, the current one is marked, and the session is named.
	// Cursor and check mark both on the current entry: opening the picker shows the
	// state before anything is pressed.
	expect(screen).toContain("› ✓ low");
	expect(screen).toContain("inherit");
	expect(screen).toContain("none");
	expect(screen).toContain("follows the session — it runs \"medium\"");
	expect(screen).toContain("sends no level — the provider's default applies");

	// Enter on the pre-selected entry returns the stored value itself, so a label
	// change can never silently rewrite the setting.
	picker.handleInput("\r");
	expect(picked).toBe("low");
});

test("an undeclared level keeps its own reserve entry and the row says what is used instead", async () => {
	const theme = { fg: (_color: string, text: string) => text };
	const model = makeModel("prov", "undeclared-rows", 64000);
	// No xhigh in this model's definition, but the file still holds one — the state a
	// model switch leaves behind.
	writeRawSettings({ model: "session", reasoning: "xhigh", thinkingHeadroom: { xhigh: 20000 } });
	const { ctx } = makeCtx({ sessionId: "undeclared-rows", model, available: [model], thinkingLevel: "medium" });
	(ctx as Any).mode = "tui";
	(ctx.ui as Any).custom = async (factory: Any) => {
		factory({}, theme, {}, () => {});
		return undefined;
	};
	await command.handler("", ctx);

	const row = (id: string) => settingsListCalls.at(-1)!.items.find((i: Any) => i.id === id);
	// The reserve row edits the selected level's entry, so it keeps that entry's number.
	expect(row("thinkingHeadroom").label).toBe("Thinking room (xhigh)");
	expect(row("thinkingHeadroom").currentValue).toBe("20000");
	// And the description says which reserve compaction will use meanwhile.
	expect(row("thinkingHeadroom").description).toContain('declares no "xhigh"');
	expect(row("thinkingHeadroom").description).toContain('compaction sends "high"');
	expect(row("thinkingHeadroom").description).toContain("16.4k");
	// The row itself says what the definition declares.
	expect(row("thinking").currentValue).toBe("xhigh · not declared");
});

test("with no summarizer the row still names the session level and says nothing is sent", async () => {
	const theme = { fg: (_color: string, text: string) => text };
	// model: null — stock compaction runs, but /compact-model still opens; the screen
	// has to describe that state instead of pretending a summarizer exists.
	writeRawSettings({ model: null });
	const { ctx } = makeCtx({ sessionId: "no-summarizer", model: makeModel("chat", "main"), thinkingLevel: "medium" });
	(ctx as Any).mode = "tui";
	(ctx.ui as Any).custom = async (factory: Any) => {
		factory({}, theme, {}, () => {});
		return undefined;
	};
	await command.handler("", ctx);

	const row = settingsListCalls.at(-1)!.items.find((i: Any) => i.id === "thinking");
	// The session level is real, so it is named; the missing summarizer is why
	// nothing would be sent, and the row says exactly that.
	expect(row.currentValue).toBe("inherit · session medium · no summarizer");

	const picker = row.submenu(row.currentValue, () => {});
	expect(picker.render(100).join("\n")).toContain('session: "medium" — no summarizer, so nothing is sent');
});

test("a stored level on a model that declares no level at all promises no substitution", async () => {
	const theme = { fg: (_color: string, text: string) => text };
	// A summarizer without reasoning support declares only "off", which the picker
	// filters out — so there is no declared level to fall back to.
	const plain = makeModel("prov", "no-levels", 64000, "test-api", false);
	writeRawSettings({ model: "session", reasoning: "xhigh" });
	const { ctx } = makeCtx({ sessionId: "no-levels", model: plain, available: [plain] });
	(ctx as Any).mode = "tui";
	(ctx.ui as Any).custom = async (factory: Any) => {
		factory({}, theme, {}, () => {});
		return undefined;
	};
	await command.handler("", ctx);

	const row = settingsListCalls.at(-1)!.items.find((i: Any) => i.id === "thinking");
	expect(row.currentValue).toBe("xhigh · not declared");

	const screen = row.submenu(row.currentValue, () => {}).render(100).join("\n");
	// With no declared level at all the note cannot promise a substitute: it says
	// nothing is sent, and the substitution wording must be absent.
	expect(screen).toContain("declares no level at all — nothing is sent");
	expect(screen).not.toContain("compaction sends");
});

test("usage is split: accepted replies stay separate from discarded ones", async () => {
	const model = makeModel("prov", "usage-model", 16000);
	writeRawSettings({ model: "session" });
	const { ctx } = makeCtx({ sessionId: "usage-split", model, available: [model] });

	const usage = (input: number, output: number) => ({
		input,
		output,
		cacheRead: 0,
		cacheWrite: 0,
		totalTokens: input + output,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	});
	let call = 0;
	const reply = async () => {
		call++;
		// The first reply is paid for and thrown away (length cap → split);
		// the two halves produce the text that survives.
		return call === 1
			? { content: [{ type: "text", text: "## Goal\ncut" }], stopReason: "length", usage: usage(1000, 8) }
			: { content: [{ type: "text", text: "## Goal\nhalf" }], stopReason: "stop", usage: usage(600, 100) };
	};
	(ctx.modelRegistry as Any).complete = reply;
	(ctx.modelRegistry as Any).streamSimple = () => ({ result: reply });

	const result = await compactHandler(makeEvent(turns(6, "usage-split")), ctx);
	const budgets = result.compaction.details;

	expect(call).toBe(3); // one discarded reply, two accepted halves
	expect(budgets.usageDiscarded.input).toBe(1000);
	expect(budgets.usageDiscarded.output).toBe(8);
	expect(budgets.usageAccepted.input).toBe(1200);
	expect(budgets.usageAccepted.output).toBe(200);
	// The reported total is the money truth: accepted + discarded.
	expect(result.compaction.usage.input).toBe(2200);
	expect(result.compaction.usage.output).toBe(208);
});

// ---------------------------------------------------------------------------
// Images
// ---------------------------------------------------------------------------

test("image base64 is replaced by compact tags before chunking and summarizing", async () => {
	const imageData = "A".repeat(400_000); // one screenshot's base64, ~293 KB decoded
	const userImage = {
		role: "user",
		content: [
			{ type: "text", text: "what is wrong in this screenshot?" },
			{ type: "image", data: imageData, mimeType: "image/png" },
		],
	};
	const atFileImage = {
		role: "user",
		content: [
			{ type: "text", text: '<file name="/home/u/photo.jpg"></file>\n' },
			{ type: "image", data: imageData, mimeType: "image/jpeg" },
		],
	};
	const readCall = {
		role: "assistant",
		content: [{ type: "toolCall", id: "call-read", name: "read", arguments: { path: "/tmp/shot.png" } }],
	};
	const readResult = {
		role: "toolResult",
		toolCallId: "call-read",
		toolName: "read",
		content: [
			{ type: "text", text: "Read image file [image/png]" },
			{ type: "image", data: imageData, mimeType: "image/png" },
		],
	};
	const screenshotCall = {
		role: "assistant",
		content: [{ type: "toolCall", id: "call-shot", name: "browser_screenshot", arguments: {} }],
	};
	const screenshotResult = {
		role: "toolResult",
		toolCallId: "call-shot",
		toolName: "browser_screenshot",
		content: [{ type: "image", data: imageData, mimeType: "image/png" }],
	};
	const assistant = { role: "assistant", content: "ok" };
	const messages = [userImage, assistant, atFileImage, assistant, readCall, readResult, screenshotCall, screenshotResult, assistant];

	writeRawSettings({ model: "prov/summarizer" });
	const summarizer = makeModel("prov", "summarizer", 16000);
	const { ctx, completeCalls } = makeCtx({
		sessionId: "images-tags",
		model: makeModel("prov", "main", 16000),
		available: [summarizer],
	});

	const result = await compactHandler(makeEvent(messages), ctx);

	expect(result?.compaction).toBeDefined();
	// Four images across two turns read as ~530k chars of base64 — each image
	// turn became its own oversized chunk and its own summarizer request. With
	// tags the whole history fits one chunk and one request.
	expect(result.compaction.details.chunks).toBe(1);
	expect(completeCalls.length).toBe(1);

	const prompt = completeCalls[0].context.messages[0].content[0].text;
	expect(prompt).not.toContain(imageData.slice(0, 64));
	expect(prompt).toContain("[image: image/png, 293 KB]");
	expect(prompt).toContain("[image: image/jpeg, 293 KB, /home/u/photo.jpg]");
	expect(prompt).toContain("[image: image/png, 293 KB, /tmp/shot.png]");
	expect(prompt).toContain("[image: image/png, 293 KB, tool: browser_screenshot]");
	expect(prompt.match(/\[image:/g)?.length).toBe(4);

	// The kept tail and session storage still hold the real image blocks.
	expect(messages[0].content[1].type).toBe("image");
	expect(messages[0].content[1].data).toBe(imageData);
	expect(readResult.content[1].type).toBe("image");
});

test("thinking blocks are not counted in chunk sizing", async () => {
	// A long reasoning block is as large as an image payload, and pi's
	// serializer drops thinking just like image bytes. Counted, each turn here
	// measures ~133k tokens and becomes its own chunk; skipped, it all fits one.
	const reasoning = "t".repeat(400_000);
	const assistantTurn = (label: string) => ({
		role: "assistant",
		content: [
			{ type: "thinking", thinking: reasoning },
			{ type: "text", text: `answer ${label}` },
		],
	});
	const messages = [
		{ role: "user", content: "first question" },
		assistantTurn("one"),
		{ role: "user", content: "second question" },
		assistantTurn("two"),
		{ role: "user", content: "third question" },
		assistantTurn("three"),
	];

	writeRawSettings({ model: "prov/summarizer" });
	const summarizer = makeModel("prov", "summarizer", 16000);
	const { ctx } = makeCtx({
		sessionId: "thinking-size",
		model: makeModel("prov", "main", 16000),
		available: [summarizer],
	});

	const result = await compactHandler(makeEvent(messages), ctx);

	expect(result?.compaction).toBeDefined();
	expect(result.compaction.details.chunks).toBe(1);
});

test("large tool results are sized as pi serializes them, truncated to 2000 chars", async () => {
	// Counting every character of a tool result inflated the estimate; pi's
	// serializeConversation keeps the first 2000 and drops the rest.
	const longOutput = "x".repeat(40_000);
	const toolTurn = (label: string) => [
		{ role: "user", content: `question ${label}` },
		{
			role: "assistant",
			content: [{ type: "toolCall", id: `call-${label}`, name: "bash", arguments: { command: "cat big.log" } }],
		},
		{
			role: "toolResult",
			toolCallId: `call-${label}`,
			toolName: "bash",
			content: [{ type: "text", text: longOutput }],
		},
	];
	const messages = [...toolTurn("one"), ...toolTurn("two"), ...toolTurn("three")];

	writeRawSettings({ model: "prov/summarizer" });
	const summarizer = makeModel("prov", "summarizer", 16000);
	const { ctx, completeCalls } = makeCtx({
		sessionId: "tool-result-size",
		model: makeModel("prov", "main", 16000),
		available: [summarizer],
	});

	const result = await compactHandler(makeEvent(messages), ctx);

	expect(result?.compaction).toBeDefined();
	// Counted in full, 120k chars of output would be ~40k tokens and each turn
	// its own chunk; truncated like the real prompt it fits one chunk.
	expect(result.compaction.details.chunks).toBe(1);
	expect(completeCalls.length).toBe(1);
	const prompt = completeCalls[0].context.messages[0].content[0].text;
	expect(prompt).toContain("more characters truncated");
});
