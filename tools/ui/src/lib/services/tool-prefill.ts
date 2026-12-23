// 0547. Local to one flow. Nothing from a control response enters chat history.
import type { AgenticMessage, AgenticToolCallList } from '$lib/types/agentic';
import type { ApiChatCompletionRequest, ApiLlamaCppServerProps } from '$lib/types/api';
import { ToolWindow, type ToolPair, type ToolWindowStats } from './tool-window';
import type { ToolExecutionResult } from '$lib/types';

type Entry = {
	key: string;
	source: string;
	definition: { function: { name: string } };
};
type Wire = ApiChatCompletionRequest & {
	chat_template_kwargs?: unknown;
	cache_prompt?: boolean;
	n?: number;
	id_slot?: number;
	parallel_tool_calls?: boolean;
	tool_prefill_ticket?: string;
	tool_prefill_confirm?: string;
};
type Timing = {
	depth: number;
	end: number;
	duration: number;
	parallelStart?: number;
	secondDone: boolean;
};
type Owner = {
	maxPrefix: number;
	stats?: (stats: ToolWindowStats) => void;
	current: () => boolean;
	headers: () => Record<string, string>;
	endpoint: string;
	signal?: AbortSignal;
};
type Claim = {
	ticket: string;
	headers: string;
	wire: Wire;
	reasoning: boolean;
	prefix?: string;
	confirm?: string;
};

// Bind the protocol to this flow. Recheck the original object and the values
// governing the decision, including in-place changes, before every use.
export function toolPrefillSession(server: {
	props: ApiLlamaCppServerProps | null;
	isModelMode: boolean;
	uiSettings?: Record<string, unknown>;
}) {
	const props = server.props;
	const cap = props?.tool_prefill;
	if (!props || !cap || typeof cap !== 'object' || Array.isArray(cap)) return;
	const { max_prefix: maxPrefix, batch_rows: batchRows, cancel } = cap;
	const context = props.default_generation_settings?.n_ctx;
	// The measured policy covers one 2048-row batch. A v1 delta needs
	// strictly more than two batches of additional input at the server.
	if (batchRows !== 2048 || !Number.isSafeInteger(context) || !Number.isSafeInteger(maxPrefix) ||
		maxPrefix < 1 || maxPrefix > context - (2 * batchRows + 1) || typeof cancel !== 'boolean') return;
	const current = () =>
		server.props === props &&
		props.tool_prefill === cap &&
		server.isModelMode === true &&
		(props.role === undefined || props.role === 'model') &&
		props.total_slots === 1 &&
		props.default_generation_settings?.n_ctx === context &&
		server.uiSettings?.q38ToolPrefill === true &&
		server.uiSettings?.q38ToolAdaptive === true &&
		cap.version === 1 &&
		cap.mode === 'delta' &&
		cap.batch_rows === batchRows &&
		cap.max_prefix === maxPrefix &&
		cap.cancel === cancel;
	return current() ? { maxPrefix, current } : undefined;
}

// Eligibility for a hint differs from permission to execute anything.
// Actual calls still belong to the existing tool loop.
export function controls(
	calls: AgenticToolCallList,
	entries: Entry[],
	currentKey: (name: string) => string | null
): boolean {
	return (
		calls.length === 2 &&
		calls[0].id !== calls[1].id &&
		calls.every((call) => {
			const name = call.function.name;
			const source = name === 'get_datetime' ? 'browser' : 'server';
			if (
				!call.id ||
				call.type !== 'function' ||
				!['get_datetime', 'get_info', 'file_glob_search', 'read_file', 'grep_search'].includes(name)
			)
				return false;
			const candidates = entries.filter((e) => e.definition.function.name === name);
			const key = source + ':' + name;
			return (
				candidates.length === 1 &&
				candidates[0].key === key &&
				candidates[0].source === source &&
				currentKey(name) === key
			);
		})
	);
}

function tinyPath(path: unknown): path is string {
	return (
		typeof path === 'string' &&
		path.length <= 240 &&
		/^[a-zA-Z0-9_][a-zA-Z0-9_.-]*(\/[a-zA-Z0-9_][a-zA-Z0-9_.-]*)*$/.test(path)
	);
}

type Args = Record<string, unknown>;
function pairArgs(call: AgenticToolCallList[number], cwd?: string): Args | null {
	const name = call.function.name;
	if (typeof call.function.arguments !== 'string') return null;
	const args = JSON.parse(call.function.arguments || '{}');
	if (!args || typeof args !== 'object' || Array.isArray(args)) return null;
	if (name === 'get_datetime' || name === 'get_info')
		return Object.keys(args).length === 0 ? {} : null;
	// Files/grep can run repository-specific git helpers. Directory-only uses the
	// server's fixed find expression with an integer depth and a positional base.
	if (
		name !== 'file_glob_search' ||
		!cwd ||
		args.type !== 'dir' ||
		!tinyPath(args.path) ||
		!Number.isInteger(args.max_depth) ||
		args.max_depth < 1 ||
		args.max_depth > 3 ||
		(args.limit !== undefined &&
			(!Number.isInteger(args.limit) || args.limit < 1 || args.limit > 100)) ||
		Object.keys(args).some((k) => !['type', 'path', 'max_depth', 'limit'].includes(k))
	)
		return null;
	return args;
}

export function independent(calls: AgenticToolCallList, cwd: string | undefined): Args[] | null {
	if (
		calls.length !== 2 ||
		(cwd !== undefined && (!cwd?.startsWith('/') || !tinyPath(cwd.slice(1))))
	)
		return null;
	try {
		const [a, b] = calls.map((call) => pairArgs(call, cwd));
		if (!a || !b) return null;
		if (
			calls[0].function.name === calls[1].function.name &&
			(!a.path || !b.path || String(a.path).split('/')[0] === String(b.path).split('/')[0])
		)
			return null;
		return [a, b];
	} catch {
		return null;
	}
}

export async function timed(work: () => Promise<ToolExecutionResult>) {
	const start = performance.now();
	const at = Date.now();
	try {
		return { start, at, value: await work(), end: performance.now() };
	} catch (error) {
		return { start, at, error, end: performance.now() };
	}
}

function subset(wire: Wire, messages: unknown[]) {
	const { tools, parallel_tool_calls, chat_template_kwargs, reasoning_effort } = wire;
	return { messages, tools, parallel_tool_calls, chat_template_kwargs, reasoning_effort };
}

export class ToolHint {
	readonly tasks = new AbortController();
	private claim?: Claim;
	private completion?: string;
	private pending?: AbortController;
	private owner: Owner;
	private readonly window: ToolWindow;
	private pair?: ToolPair;
	resetTiming() {
		this.window.reset();
		this.pair = undefined;
	}
	constructor(owner: Owner) {
		this.owner = owner;
		this.window = new ToolWindow();
	}
	close() {
		this.stop();
		this.resetTiming();
		this.tasks.abort();
	}
	stop() {
		this.skipControl();
		this.claim = this.completion = undefined;
	}
	// A rejected hint or a failed first read must not discard the other
	// authorized call. Check its owner again when consuming the result.
	skipControl() {
		this.pending?.abort();
		this.pending = undefined;
		if (this.claim) this.claim.prefix = this.claim.confirm = undefined;
	}
	private current() {
		const target = new URL(this.owner.endpoint, document.baseURI);
		return (
			!this.tasks.signal.aborted &&
			!this.owner.signal?.aborted &&
			this.owner.current() &&
			target.origin === location.origin &&
			target.pathname.endsWith('/v1/chat/completions/control') &&
			!target.search &&
			!target.hash &&
			!target.username &&
			!target.password
		);
	}
	begin(wire: Wire, reasoning: boolean) {
		const old = this.claim && { ...this.claim };
		this.stop();
		try {
			if (
				!this.current() ||
				wire.stream !== true ||
				wire.cache_prompt === false ||
				(wire.id_slot !== undefined && wire.id_slot !== 0) ||
				(wire.n !== undefined && wire.n !== 1) ||
				wire.parallel_tool_calls === false ||
				!wire.tools?.length ||
				!wire.messages.length ||
				'continue_final_message' in wire ||
				'tool_prefill_ticket' in wire ||
				'tool_prefill_confirm' in wire ||
				wire.messages.some(
					(m) =>
						m.content != null &&
						typeof m.content !== 'string' &&
						(!Array.isArray(m.content) ||
							m.content.some((c) => c.type !== 'text' || typeof c.text !== 'string'))
				)
			)
				return;
			const headers = JSON.stringify(this.owner.headers());
			if (!old || old.headers !== headers || old.wire.model !== wire.model || this.pair)
				this.resetTiming();
			const ticket = Array.from(crypto.getRandomValues(new Uint8Array(16)), (x) =>
				x.toString(16).padStart(2, '0')
			).join('');
			if (
				old?.confirm &&
				old.headers === headers &&
				old.wire.model === wire.model &&
				JSON.stringify(subset(wire, wire.messages)) === old.confirm
			)
				wire.tool_prefill_confirm = old.ticket;
			wire.tool_prefill_ticket = ticket;
			wire.id_slot = 0;
			this.claim = { wire, ticket, reasoning, headers };
		} catch {
			this.stop();
		}
	}
	identify(id: string) {
		this.completion = id;
	}
	allows(calls: AgenticToolCallList, entries: Entry[]) {
		const p = this.claim;
		return (
			!!p &&
			!!this.completion &&
			this.current() &&
			p.headers === JSON.stringify(this.owner.headers()) &&
			calls.every((c) => {
				const matches = p.wire.tools?.filter((t) => t.function?.name === c.function.name);
				const live = entries.find((e) => e.definition.function.name === c.function.name);
				return (
					matches?.length === 1 &&
					live &&
					JSON.stringify(matches[0]) === JSON.stringify(live.definition)
				);
			})
		);
	}
	// The previous request already contains normalized server-ready messages.
	// Reproduce the foreground field order and reasoning visibility for the new suffix.
	result(messages: AgenticMessage[], i: number, timing?: Timing) {
		try {
			const p = this.claim;
			if (
				!p ||
				!this.completion ||
				!this.current() ||
				i > 1 ||
				p.headers !== JSON.stringify(this.owner.headers())
			)
				return this.skipControl();
			const assistant = messages.at(-2 - i);
			const last = messages.at(-1);
			if (
				assistant?.role !== 'assistant' ||
				assistant.tool_calls?.length !== 2 ||
				last?.role !== 'tool' ||
				typeof last.content !== 'string' ||
				!last.content.trim() ||
				assistant.tool_calls[i].id !== last.tool_call_id ||
				messages.length !== p.wire.messages.length + 2 + i
			)
				return this.skipControl();
			// Only pre-granted pairs contribute. A permission dialog has no timing value.
			if (!timing) {
				this.resetTiming();
				return this.skipControl();
			}
			if (i === 0) {
				const kinds = ['get_datetime', 'get_info', 'file_glob_search', 'read_file', 'grep_search'];
				const ids = assistant.tool_calls.map((c) => kinds.indexOf(c.function.name));
				if (ids.some((id) => id < 0)) return this.skipControl();
				const op = ids[0] * 5 + ids[1] + (timing.parallelStart === undefined ? 0 : 25);
				// Zero suppresses this sample. ToolWindow applies its own measured ceiling.
				const depth = timing.depth <= this.owner.maxPrefix ? timing.depth : 0;
				this.pair = this.window.begin(op, new TextEncoder().encode(last.content).length,
					depth, timing.end, timing.parallelStart ?? timing.end);
				if (timing.secondDone) return this.skipControl();
			} else if (this.pair) {
				const stats = this.window.finish(this.pair, timing.end, timing.duration);
				this.pair = undefined;
				this.owner.stats?.(stats);
				if (!p.prefix) return;
			}
			const previous = [
				...p.wire.messages,
				{
					content: assistant.content,
					role: assistant.role,
					tool_calls: assistant.tool_calls,
					reasoning_content: p.reasoning ? assistant.reasoning_content || undefined : undefined
				}
			];
			for (const m of messages.slice(-1 - i)) {
				if (m.role !== 'tool' || typeof m.content !== 'string') return this.skipControl();
				if (i === 1 && m === last && p.prefix !== JSON.stringify(subset(p.wire, previous)))
					return this.skipControl();
				previous.push({ content: m.content, role: m.role, tool_call_id: m.tool_call_id });
			}
			const part = subset(p.wire, previous);
			if (i === 1) {
				p.confirm = JSON.stringify(part);
				return;
			}
			if (p.prefix) return this.skipControl();
			const body = JSON.stringify({
				action: 'tool_prefill',
				id: this.completion,
				ticket: p.ticket,
				id_slot: 0,
				...part
			});
			if (new TextEncoder().encode(body).byteLength > 8388608) return this.skipControl();
			if (!this.pair || !this.window.decide(this.pair, performance.now()))
				return this.skipControl();
			const controller = (this.pending = new AbortController());
			const signal = AbortSignal.any([
				controller.signal,
				AbortSignal.timeout(8000),
				...(this.owner.signal ? [this.owner.signal] : [])
			]);
			p.prefix = JSON.stringify(part);
			void fetch(this.owner.endpoint, {
				method: 'POST',
				headers: this.owner.headers(),
				body,
				signal,
				credentials: 'same-origin',
				mode: 'same-origin',
				redirect: 'error'
			})
				.then(async (res) => {
					const ok = res.ok && (await res.json()).success === true;
					if (this.claim === p && !ok) this.skipControl();
				})
				.catch(() => {
					if (this.claim === p) this.skipControl();
				});
		} catch {
			this.skipControl();
		}
	}
}
