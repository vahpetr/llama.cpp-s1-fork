import { afterEach, expect, it, vi } from 'vitest';
import { ToolWindow, type ToolWindowStats } from '$lib/services/tool-window';
import { ToolHint, toolPrefillSession } from '$lib/services/tool-prefill';
import type { ApiLlamaCppServerProps } from '$lib/types/api';
import type { AgenticMessage } from '$lib/types/agentic';

function endpoint() {
	return {
		props: {
			total_slots: 1,
			default_generation_settings: { n_ctx: 524288 },
			model_path: '/any/model',
			build_info: 'unrelated-build',
			tool_prefill: { version: 1, mode: 'delta', batch_rows: 2048, max_prefix: 520191, cancel: false }
		} as ApiLlamaCppServerProps,
		isModelMode: true,
		uiSettings: { q38ToolPrefill: true, q38ToolAdaptive: true } as Record<string, unknown>
	};
}

it('accepts v1 across builds, models and context sizes without writing to /props', () => {
	const s = endpoint();
	expect(toolPrefillSession(s)?.maxPrefix).toBe(520191);
	s.props.default_generation_settings.n_ctx = 32768;
	s.props.build_info = '';
	s.props.model_path = '';
	Object.assign(s.props.tool_prefill!, { max_prefix: 28671, cancel: true });
	const before = structuredClone(s.props);
	expect(toolPrefillSession(s)?.maxPrefix).toBe(28671);
	expect(s.props).toEqual(before);
});

it('requires two actual opt-ins and one local model slot, never infers support from a version', () => {
	for (const flag of ['q38ToolPrefill', 'q38ToolAdaptive']) {
		for (const other of [undefined, false, 'true', 1, null]) {
			const s = endpoint();
			s.uiSettings[flag] = other;
			expect(toolPrefillSession(s)).toBeUndefined();
		}
	}
	const s = endpoint();
	expect(toolPrefillSession({ ...s, isModelMode: false })).toBeUndefined();
	expect(toolPrefillSession({ ...s, props: null })).toBeUndefined();
	for (const fields of [
		{ total_slots: 2 }, { total_slots: '1' }, { role: 'router' }, { role: 'unknown' },
		{ default_generation_settings: { n_ctx: 524287 } }, { default_generation_settings: null },
		{ tool_prefill: undefined, build_info: 'b11402-ffb9df672-qwen38-r6-latency-adaptive' },
		{ tool_prefill: null }, { tool_prefill: true }
	]) {
		const test = endpoint();
		Object.assign(test.props, fields);
		expect(toolPrefillSession(test)).toBeUndefined();
	}
});

it('rejects unknown protocols, unqualified row sizes, malformed bounds and cancellation flags', () => {
	for (const changes of [
		{ version: 2 }, { version: '1' }, { mode: 'checkpoint' }, { mode: null },
		{ batch_rows: 1024 }, { batch_rows: '2048' }, { cancel: undefined }, { cancel: 1 },
		...[0, -1, 1.1, Infinity, NaN, '2048', 520192].map((max_prefix) => ({ max_prefix }))
	]) {
		const s = endpoint();
		Object.assign(s.props.tool_prefill!, changes);
		expect(toolPrefillSession(s)).toBeUndefined();
	}
});

it('invalidates a previously accepted flow on replacement or in-place changes', () => {
	for (const mutate of [
		(s: ReturnType<typeof endpoint>) => { s.props = { ...s.props }; },
		(s: ReturnType<typeof endpoint>) => { s.props.tool_prefill = { ...s.props.tool_prefill! }; },
		(s: ReturnType<typeof endpoint>) => { s.props.tool_prefill!.max_prefix--; },
		(s: ReturnType<typeof endpoint>) => { s.props.tool_prefill!.cancel = true; },
		(s: ReturnType<typeof endpoint>) => { s.props.tool_prefill!.batch_rows++; },
		(s: ReturnType<typeof endpoint>) => { s.props.default_generation_settings.n_ctx++; },
		(s: ReturnType<typeof endpoint>) => { s.uiSettings.q38ToolAdaptive = false; },
		(s: ReturnType<typeof endpoint>) => { s.isModelMode = false; }
	]) {
		const s = endpoint();
		const flow = toolPrefillSession(s);
		expect(flow?.current()).toBe(true);
		mutate(s);
		expect(flow?.current()).toBe(false);
	}
});

it('learns from skips, charges overlap, handles reverse order, resets on interruption', () => {
	const w = new ToolWindow();
	let now = 0;
	function drive(gap: number, elapsed = 10, valid = true) {
		const p = w.begin(2, 22000, 66000, now + elapsed, now);
		now += elapsed;
		if (gap > 0) w.decide(p, now + 1);
		const stats = w.finish(p, now + gap, elapsed + gap, valid);
		now += 12000;
		return stats.reason;
	}
	expect([drive(4300), drive(4200), drive(4800)]).toEqual(['cold', 'cold', 'cold']);
	expect(drive(4300, 1000)).toBe('short');
	expect(drive(4100)).toBe('send');
	expect(drive(-5)).toBe('finished');
	expect(drive(4800)).toBe('short');
	expect(drive(5000, 10, false)).toBe('interrupted');
	expect(drive(4300)).toBe('cold');
});

afterEach(() => vi.unstubAllGlobals());
it('uses the original wire protocol only after three consistent gaps and forgets a rotated owner', () => {
	vi.stubGlobal('document', { baseURI: 'http://localhost/' });
	vi.stubGlobal('location', { origin: 'http://localhost' });
	vi.stubGlobal('fetch', vi.fn(async () => new Response('{"success":true}')));
	let now = 0;
	vi.stubGlobal('performance', { now: () => now });
	const events: ToolWindowStats[] = [];
	let auth = 'test-a';
	const hint = new ToolHint({
		maxPrefix: 520191,
		current: () => true,
		headers: () => ({ Authorization: auth }),
		endpoint: './v1/chat/completions/control',
		stats: (s) => events.push(s)
	});
	const calls = [0, 1].map((i) => ({
		id: 't' + i, type: 'function', function: { name: 'read_file', arguments: '{}' }
	}));
	for (let i = 0; i < 5; i++) {
		if (i === 4) auth = 'test-b';
		const input = [{ role: 'user', content: 'record' }];
		hint.begin({ stream: true, messages: input, tools: [{ type: 'function', function: { name: 'read_file' } }] } as Parameters<ToolHint['begin']>[0], true);
		hint.identify('test');
		const rows = [...input, { role: 'assistant', tool_calls: calls },
			{ role: 'tool', tool_call_id: 't0', content: 'a' }] as AgenticMessage[];
		hint.result(rows, 0, { depth: 65500, end: now, duration: 1, secondDone: false });
		now += 5000;
		rows.push({ role: 'tool', tool_call_id: 't1', content: 'b' } as AgenticMessage);
		hint.result(rows, 1, { depth: 65500, end: now, duration: 5000, secondDone: true });
	}
	expect(events.map((e) => e.reason)).toEqual(['cold', 'cold', 'cold', 'send', 'cold']);
	expect(fetch).toHaveBeenCalledTimes(1);
	const req = JSON.parse(String(vi.mocked(fetch).mock.calls[0][1]?.body));
	expect(req.action).toBe('tool_prefill');
	expect(req.messages.at(-1).content).toBe('a');
	expect(req).not.toHaveProperty('adaptive');
	hint.close();
});

it('checks both server and measured limits before sending on a warm timing history', () => {
	vi.stubGlobal('document', { baseURI: 'http://localhost/' });
	vi.stubGlobal('location', { origin: 'http://localhost' });
	vi.stubGlobal('fetch', vi.fn(async () => new Response('{"success":true}')));
	let now = 0;
	vi.stubGlobal('performance', { now: () => now });
	for (const [maxPrefix, boundary] of [[32700, 32700], [520191, 131008]]) {
		const events: ToolWindowStats[] = [];
		const hint = new ToolHint({
			maxPrefix,
			current: () => true,
			headers: () => ({}),
			endpoint: './v1/chat/completions/control',
			stats: (s) => events.push(s)
		});
		for (const depth of [boundary, boundary, boundary, boundary + 1, boundary]) {
			const input = [{ role: 'user', content: 'record' }];
			hint.begin({ stream: true, messages: input, tools: [{ type: 'function', function: { name: 'read_file' } }] } as Parameters<ToolHint['begin']>[0], true);
			hint.identify('test');
			const calls = [0, 1].map((i) => ({
				id: 't' + i, type: 'function', function: { name: 'read_file', arguments: '{}' }
			}));
			const rows = [...input, { role: 'assistant', tool_calls: calls },
				{ role: 'tool', tool_call_id: 't0', content: 'a' }] as AgenticMessage[];
			hint.result(rows, 0, { depth, end: now, duration: 1, secondDone: false });
			now += 9000;
			rows.push({ role: 'tool', tool_call_id: 't1', content: 'b' } as AgenticMessage);
			hint.result(rows, 1, { depth, end: now, duration: 9000, secondDone: true });
		}
		expect(events.map((e) => e.reason)).toEqual(['cold', 'cold', 'cold', 'depth', 'send']);
		hint.close();
	}
	expect(fetch).toHaveBeenCalledTimes(2);
});
