import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { controls, independent, timed, ToolHint } from '$lib/services/tool-prefill';
import type { AgenticMessage, AgenticToolCallList } from '$lib/types/agentic';
import { ToolWindow } from '$lib/services/tool-window';

const server = 'server',
	browser = 'browser';
const endpoint = './v1/chat/completions/control';
const entry = (name: string, source = server) => ({
	key: source + ':' + name,
	source,
	definition: { type: 'function', function: { name } }
});
const entries = [
	entry('get_datetime', browser),
	entry('get_info'),
	entry('file_glob_search'),
	entry('read_file')
];
const key = (name: string) => entries.find((e) => e.definition.function.name === name)?.key ?? null;
const glob = (path: string) => ({ type: 'dir', max_depth: 2, path });
function pair(
	a = 'file_glob_search',
	b = 'file_glob_search',
	x: unknown = glob('src'),
	y: unknown = glob('tests')
) {
	return [a, b].map((name, i) => ({
		type: 'function',
		id: 'call_' + i,
		function: { name, arguments: JSON.stringify(i ? y : x) }
	})) as AgenticToolCallList;
}
const input = [{ content: 'Public context.', role: 'user' }];
const suffix = [
	{
		content: undefined,
		role: 'assistant',
		tool_calls: pair(),
		reasoning_content: 'public reasoning'
	},
	{ content: 'First.', role: 'tool', tool_call_id: 'call_0' },
	{ content: 'Second.', role: 'tool', tool_call_id: 'call_1' }
];
type Wire = Parameters<ToolHint['begin']>[0];
function wire(messages: unknown[] = input) {
	return {
		messages,
		tools: entries.map((e) => e.definition),
		stream: true,
		chat_template_kwargs: { preserve_thinking: true }
	} as Wire;
}
function fixture() {
	let current = true,
		auth = 'a';
	const controller = new AbortController();
	const hint = new ToolHint({
		maxPrefix: 520191,
		current: () => current,
		headers: () => ({ Authorization: auth }),
		endpoint,
		signal: controller.signal
	});
	const original = wire();
	hint.begin(original, true);
	hint.identify('completion_1');
	function emit(i: number) {
		hint.result([...input, ...suffix.slice(0, i + 2)] as AgenticMessage[], i, {
			depth: 4096, end: performance.now(), duration: 1, secondDone: false
		});
	}
	return {
		hint,
		original,
		emit,
		controller,
		revoke: () => (current = false),
		rotate: () => (auth = 'changed')
	};
}
beforeEach(() => {
	// These protocol tests isolate wire ownership after a positive time decision.
	vi.spyOn(ToolWindow.prototype, 'decide').mockImplementation((p) => p.stats.budgetMs > 0);
	vi.stubGlobal('document', { baseURI: 'http://localhost/' });
	vi.stubGlobal('location', { origin: 'http://localhost' });
	vi.stubGlobal(
		'fetch',
		vi.fn(async () => new Response('{"success":true}'))
	);
});
afterEach(() => { vi.restoreAllMocks(); vi.unstubAllGlobals(); });

describe('0547 server and tools', () => {
	it('restricts source, name and call ID ownership', () => {
		expect(controls(pair(), entries, key)).toBe(true);
		expect(controls(pair(), [...entries, entry('file_glob_search', 'mcp')], key)).toBe(false);
		expect(controls(pair(), [...entries, entry('file_glob_search', 'custom')], key)).toBe(false);
		expect(controls(pair(), entries, () => null)).toBe(false);
		expect(controls(pair(), entries, () => 'mcp-foreign:file_glob_search')).toBe(false);
		const dup = pair();
		dup[1].id = dup[0].id;
		expect(controls(dup, entries, key)).toBe(false);
		for (const name of [
			'unknown',
			'edit_file',
			'exec_shell_command',
			'read_media',
			'run_javascript'
		])
			expect(controls(pair(name), [...entries, entry(name)], (n) => server + ':' + n)).toBe(false);
	});
	it('distinguishes disjoint directories and fixed builtins', () => {
		expect(independent(pair(), '/work')).toEqual([glob('src'), glob('tests')]);
		expect(independent(pair('get_info', 'get_datetime', {}, {}), undefined)).toEqual([{}, {}]);
		expect(independent(pair('get_info', 'get_datetime', { cmd: 'x' }, {}), undefined)).toBeNull();
		for (const a of [
			'read_file',
			'grep_search',
			'edit_file',
			'exec_shell_command',
			'run_javascript'
		])
			expect(independent(pair(a), '/work')).toBeNull();
		for (const x of [
			'tests/sub',
			'.',
			'..',
			'/a',
			'-l',
			'x y',
			'a;ls',
			'a/../b',
			'name\n',
			'a//b',
			'foo/*'
		])
			expect(independent(pair(undefined, undefined, glob(x)), '/work')).toBeNull();
		for (const x of [
			{ type: 'all' },
			{ type: 'file' },
			{ max_depth: 0 },
			{ max_depth: 4 },
			{ cwd: '/tmp' },
			{ limit: 101 },
			{ runtime: 'bad' }
		])
			expect(independent(pair(undefined, undefined, { ...glob('src'), ...x }), '/work')).toBeNull();
		for (const cwd of [undefined, 'relative', '/../abc', '/bad root'])
			expect(independent(pair(), cwd)).toBeNull();
	});
	it('keeps call order even if a failure arrives first', async () => {
		const order: string[] = [];
		const calls = [
			timed(async () => {
				await new Promise((r) => setTimeout(r, 10));
				order.push('first');
				return { content: 'alpha', isError: false };
			}),
			timed(async () => {
				order.push('second');
				throw new Error('synthetic');
			})
		];
		const outcomes = await Promise.all(calls);
		expect(order).toEqual(['second', 'first']);
		expect(outcomes[0].value?.content).toBe('alpha');
		expect(outcomes[1].error).toBeInstanceOf(Error);
	});
});

describe('0547 control', () => {
	it('dispatches the first result before the second and uses the real suffix only', () => {
		const { hint, original, emit } = fixture();
		expect(original.tool_prefill_ticket).toMatch(/^[a-f0-9]{32}$/);
		expect(hint.allows(pair(), entries)).toBe(true);
		expect(
			hint.allows(
				pair(),
				entries.map((e) => ({ ...e, definition: { ...e.definition, newSchema: true } }))
			)
		).toBe(false);
		emit(0);
		expect(fetch).toHaveBeenCalledTimes(1);
		const [url, req] = vi.mocked(fetch).mock.calls[0];
		expect(url).toBe(endpoint);
		expect(req?.redirect).toBe('error');
		expect(req?.headers).toEqual({ Authorization: 'a' });
		const control = JSON.parse(String(req?.body));
		expect(control.id).toBe('completion_1');
		expect(control.ticket).toBe(original.tool_prefill_ticket);
		expect(control.messages).toEqual(JSON.parse(JSON.stringify([...input, ...suffix.slice(0, 2)])));
		expect(control.tools).toEqual(original.tools);
		emit(1);
		const final = wire([...input, ...suffix]);
		hint.begin(final, true);
		expect(req?.signal?.aborted).toBe(true);
		expect(final.tool_prefill_confirm).toBe(original.tool_prefill_ticket);
		expect(final.tool_prefill_ticket).not.toBe(original.tool_prefill_ticket);
		expect(fetch).toHaveBeenCalledTimes(1);
	});
	it('rejects changed payloads and never confirms across routes', () => {
		for (const f of ['model', 'auth', 'prefix', 'steer', 'deny', 'abort']) {
			const { hint, emit, revoke, rotate, controller } = fixture();
			emit(0);
			emit(1);
			const final = wire([...input, ...suffix]);
			if (f === 'model') final.model = 'different';
			if (f === 'auth') rotate();
			if (f === 'prefix')
				final.messages = [
					{ ...final.messages[0], content: 'different' },
					...final.messages.slice(1)
				];
			if (f === 'steer') revoke();
			if (f === 'deny') hint.close();
			if (f === 'abort') controller.abort();
			hint.begin(final, true);
			expect(final.tool_prefill_confirm).toBeUndefined();
		}
	});
	it('rejects media, reserved fields and redirects', () => {
		for (const update of [
			{ id_slot: 1 },
			{ tool_prefill_ticket: 'other' },
			{ cache_prompt: false },
			{ stream: false },
			{ n: 2 },
			{ messages: [{ role: 'user', content: [{ type: 'image_url' }] }] }
		]) {
			const { hint } = fixture();
			const request = Object.assign(wire(), update);
			hint.begin(request, true);
			expect(hint.allows(pair(), entries)).toBe(false);
		}
		vi.stubGlobal('document', { baseURI: 'https://different.invalid/' });
		const { hint, emit } = fixture();
		emit(0);
		expect(hint.allows(pair(), entries)).toBe(false);
		expect(fetch).not.toHaveBeenCalled();
	});
	it('cancels stale requests without waiting for a control or inserting any output', () => {
		const { hint, emit, controller } = fixture();
		emit(0);
		controller.abort();
		emit(1);
		const sig = vi.mocked(fetch).mock.calls[0][1]?.signal;
		expect(sig?.aborted).toBe(true);
		const final = wire([...input, ...suffix]);
		hint.begin(final, true);
		expect(final.tool_prefill_confirm).toBeUndefined();
	});
});
