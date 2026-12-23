// Real AgenticStore and permission gates. No browser, filesystem tools or HTTP.
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { agenticStore } from '$lib/stores/agentic/index.svelte';
import { ToolPermissionDecision } from '$lib/enums';
import { ToolWindow } from '$lib/services/tool-window';
import type { ToolHint } from '$lib/services/tool-prefill';

const state = vi.hoisted(() => ({
	granted: true,
	firstError: false,
	reverse: false,
	name: 'file_glob_search',
	rejected: false,
	delayed: false,
	queue: [] as string[],
	outputs: [] as string[],
	confirms: [] as boolean[],
	allowed: true,
	cwd: '/work'
}));
const definition = () => ({
	type: 'function',
	function: { name: state.name, parameters: { type: 'object', properties: {} } }
});
vi.mock('$lib/stores/tools.svelte', () => ({
	toolsStore: {
		serverTools: [{}],
		get allTools() {
			return [{ definition: definition(), key: 'server:' + state.name, source: 'server' }];
		},
		getEnabledToolsForLLM: () => [definition()],
		getPermissionKey: () => 'server:' + state.name,
		getToolSource: () => 'server',
		getToolServerLabel: () => 'server'
	}
}));
vi.mock('$lib/stores/conversations/index.svelte', () => ({
	conversationsStore: {
		onConversationsDeleted: () => {},
		getContextConfig: () => ({ autoCompact: false }),
		get activeConversation() {
			return { id: 'test', cwd: state.cwd };
		},
		preferences: { policyEnabledServerIds: () => [] }
	}
}));
vi.mock('$lib/stores/mcp/index.svelte', () => ({ mcpStore: { hasEnabledServers: () => false } }));
vi.mock('$lib/stores/permissions.svelte', () => ({
	permissionsStore: { hasTool: () => state.granted }
}));
vi.mock('$lib/stores/models/index.svelte', () => ({
	modelsStore: { models: [], props: { getModelContextSize: () => null } }
}));
vi.mock('$lib/stores/settings/index.svelte', () => ({
	settingsStore: { config: { agenticMaxTurns: 3 } }
}));
vi.mock('$lib/stores/server.svelte', () => ({
	serverStore: {
		isModelMode: true,
		get uiSettings() {
			return { q38ToolPrefill: state.allowed, q38ToolAdaptive: true };
		},
		props: {
			total_slots: 1,
			default_generation_settings: { n_ctx: 1048576 },
			tool_prefill: { version: 1, mode: 'delta', batch_rows: 2048, max_prefix: 520191, cancel: true }
		}
	}
}));
vi.mock('$lib/services/database.service', () => ({
	DatabaseService: { getConversation: async () => ({}) }
}));
vi.mock('$lib/services/read-media.service', () => ({ ReadMediaService: {} }));
vi.mock('$lib/services/sandbox.service', () => ({ SandboxService: {} }));
vi.mock('$lib/utils/api-headers', () => ({ getJsonHeaders: () => ({}) }));
vi.mock('$lib/utils', () => ({
	parseToolsSnapshot: () => [definition()],
	utf8Bytes: (s: string) => s.length,
	isAbortError: () => false
}));
vi.mock('svelte-sonner', () => ({ toast: {} }));
vi.mock('$lib/services/tools.service', () => ({
	ToolsService: {
		executeTool: async (_name: string, p: { path: string }, signal: AbortSignal, cwd: string) => {
			state.queue.push('start-' + p.path);
			expect(cwd).toBe('/work');
			await new Promise((r) => setTimeout(r, (p.path === 'a') !== state.reverse ? 3 : 25));
			if (signal.aborted) throw new DOMException('aborted', 'AbortError');
			state.queue.push('end-' + p.path);
			if (state.firstError && p.path === 'a') throw Error('synthetic failure');
			return { content: p.path, isError: false };
		}
	}
}));
vi.mock('$lib/services', () => ({
	ChatService: {
		normalizeMessagesForApi: async (m: unknown) => m,
		sendMessage: async (
			messages: never[],
			opts: Record<string, (...args: unknown[]) => void>,
			_id: string,
			_signal: AbortSignal,
			h?: ToolHint
		) => {
			const wire: Parameters<ToolHint['begin']>[0] = {
				stream: true,
				messages: structuredClone(messages),
				tools: [definition()] as never[]
			};
			h?.begin(wire, true);
			state.confirms.push(!!wire.tool_prefill_confirm);
			opts.onCompletionId('completion');
			opts.onTimings({ cache_n: 0, prompt_n: 8192, predicted_n: 64 });
			if (messages.length === 1) {
				opts.onToolCallChunk(
					JSON.stringify(
						['a', 'b'].map((path) => ({
							id: path,
							type: 'function',
							function: {
								name: state.name,
								arguments: JSON.stringify({ path, type: 'dir', max_depth: 1 })
							}
						}))
					)
				);
				opts.onComplete('', undefined, undefined, undefined, 'tool_calls');
			} else opts.onComplete('ok', undefined, undefined, undefined, 'stop');
		}
	}
}));

beforeEach(() => {
	// Isolate the permission and abort paths with a positive budget decision.
	// Real cold/slow history and bounded dispatch run in tool-prefill-adaptive.
	vi.spyOn(ToolWindow.prototype, 'decide').mockImplementation((p) => p.stats.budgetMs > 0);
	Object.assign(state, {
		granted: true,
		firstError: false,
		reverse: false,
		name: 'file_glob_search',
		rejected: false,
		delayed: false,
		queue: [],
		outputs: [],
		confirms: [],
		allowed: true,
		cwd: '/work'
	});
	vi.stubGlobal('document', { baseURI: 'http://localhost/' });
	vi.stubGlobal('location', { origin: 'http://localhost' });
	vi.stubGlobal(
		'fetch',
		vi.fn(async () => {
			state.queue.push('hint');
			return new Response(JSON.stringify({ success: !state.rejected }));
		})
	);
});
afterEach(() => { vi.restoreAllMocks(); vi.unstubAllGlobals(); });
async function drive(c = new AbortController()) {
	const result = await agenticStore.runAgenticFlow({
		conversationId: 'test',
		messages: [{ role: 'user', content: 'public' }],
		signal: c.signal,
		callbacks: {
			createToolResultMessage: async (_id: string, output: string) => {
				state.outputs.push(output);
			}
		}
	} as unknown as Parameters<typeof agenticStore.runAgenticFlow>[0]);
	if (result.error) throw result.error;
}
it('starts both approved dir-only reads before either finishes, stages and confirms', async () => {
	await drive();
	expect(state.queue).toEqual(['start-a', 'start-b', 'end-a', 'hint', 'end-b']);
	expect(state.outputs).toEqual(['a', 'b']);
	expect(state.confirms).toEqual([false, true]);
});
it('keeps result order when the second arrives first and skips the hint', async () => {
	state.reverse = true;
	await drive();
	expect(state.queue).toEqual(['start-a', 'start-b', 'end-b', 'end-a']);
	expect(state.outputs).toEqual(['a', 'b']);
	expect(state.confirms).toEqual([false, false]);
});
it('preserves the other authorized result on first failure', async () => {
	state.firstError = true;
	await drive();
	expect(state.outputs[0]).toContain('synthetic failure');
	expect(state.outputs[1]).toBe('b');
	expect(state.queue).not.toContain('hint');
	expect(state.confirms).toEqual([false, false]);
});
it('preserves the other authorized result on control rejection', async () => {
	state.rejected = true;
	await drive();
	expect(state.outputs).toEqual(['a', 'b']);
	expect(state.confirms).toEqual([false, false]);
});
it('uses ordinary sequential execution for files with a hint before starting the second', async () => {
	state.name = 'read_file';
	await drive();
	expect(state.queue).toEqual(['start-a', 'end-a', 'hint', 'start-b', 'end-b']);
	expect(state.confirms).toEqual([false, true]);
});
it('keeps baseline order and wire behaviour when the switch is off', async () => {
	state.allowed = false;
	await drive();
	expect(state.queue).toEqual(['start-a', 'end-a', 'start-b', 'end-b']);
	expect(state.confirms).toEqual([false, false]);
});
it('never starts a second operation just because one permission was granted', async () => {
	state.granted = false;
	const running = drive();
	await vi.waitFor(() => expect(agenticStore.getPendingPermissionRequest('test')).toBeTruthy(), {
		interval: 2
	});
	expect(state.queue).toEqual([]);
	agenticStore.resolvePermission('test', ToolPermissionDecision.ONCE);
	await vi.waitFor(() => expect(state.outputs).toEqual(['a']), { interval: 2 });
	expect(state.queue).toEqual(['start-a', 'end-a']);
	agenticStore.resolvePermission('test', ToolPermissionDecision.DENY);
	await running;
	expect(state.queue).not.toContain('start-b');
	expect(state.outputs[1]).toContain('denied');
	expect(state.confirms).toEqual([false, false]);
});
it('aborts both speculative paths during the pause', async () => {
	const c = new AbortController(),
		running = drive(c);
	await vi.waitFor(() => expect(state.queue).toContain('hint'), { interval: 1 });
	c.abort();
	await running;
	expect(vi.mocked(fetch).mock.calls[0][1]?.signal?.aborted).toBe(true);
	expect(state.outputs).toEqual(['a']);
	expect(state.confirms).toEqual([false]);
});
