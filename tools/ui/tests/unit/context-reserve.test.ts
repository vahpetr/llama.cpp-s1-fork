import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';

vi.mock('$app/navigation', () => ({ goto: vi.fn(async () => {}) }));

// node env unit project has no DOM, install a minimal localStorage backed by a Map
beforeAll(() => {
	const store = new Map<string, string>();
	const polyfill: Storage = {
		clear: () => store.clear(),
		getItem: (k) => (store.has(k) ? store.get(k)! : null),
		key: (i) => Array.from(store.keys())[i] ?? null,
		get length() {
			return store.size;
		},
		removeItem: (k) => {
			store.delete(k);
		},
		setItem: (k, v) => {
			store.set(k, String(v));
		}
	};

	(globalThis as unknown as { localStorage: Storage }).localStorage = polyfill;
});

import { CONTEXT_RESERVE } from '$lib/constants';
import { MessageRole, ToolSource } from '$lib/enums';
import { serverStore } from '$lib/stores/server.svelte';
import { permissionsStore } from '$lib/stores/permissions.svelte';
import { toolsStore } from '$lib/stores/tools.svelte';
import { ToolsService } from '$lib/services/tools.service';
import { ChatService } from '$lib/services/chat.service';
import { DatabaseService } from '$lib/services/database.service';
import { clearImEndCacheForTest } from '$lib/services/im-end-token';
import { AgenticGates } from '$lib/stores/agentic/gates.svelte';
import { agenticStore } from '$lib/stores/agentic/index.svelte';
import { draftMessagesStore } from '$lib/stores/chat/drafts.svelte';
import { mcpResourceStore } from '$lib/stores/mcp/resources.svelte';
import { mcpStore } from '$lib/stores/mcp/index.svelte';
import { chatStore } from '$lib/stores/chat/index.svelte';
import { conversationsStore } from '$lib/stores/conversations/index.svelte';
import { modelsStore } from '$lib/stores/models/index.svelte';
import { settingsStore } from '$lib/stores/settings/index.svelte';
import type { DatabaseConversation, DatabaseMessage } from '$lib/types/database';
import { filterByLeafNodeId } from '$lib/utils';
import {
	applyRequestCeilings,
	cappedThinkingBudget,
	compactedConversationName,
	contextBudget,
	estimateApiMessageTokens,
	estimateMessageTokens,
	joinContinuation,
	joinContinuationChecked,
	joinWithOverlap,
	legacyContextFields,
	liveContinuation,
	measureContextUsage,
	normalizeContextOverrides,
	planSummaryRequest,
	replyTokenCap,
	resolveContextReserveConfig,
	selectTailMessages,
	settleContinuation,
	settleContinuationParts,
	shouldCompactBeforeTurn,
	summaryLengthUsable,
	summaryRejection,
	tailTokenBudget,
	unfinishedTail
} from '$lib/utils/context-reserve';
import { DRIFT_GUARD_NOTES } from '$lib/utils/drift-guard';

let seq = 0;

const SUMMARY = 'SUMMARY TEXT: ' + 'the state of the work and the next steps. '.repeat(4);

function msg(role: MessageRole, content: string, extra: Partial<DatabaseMessage> = {}) {
	return {
		children: [],
		content,
		convId: 'c1',
		id: `m${++seq}`,
		parent: null,
		role,
		timestamp: seq,
		toolCalls: '',
		type: role === MessageRole.SYSTEM ? 'system' : 'text',
		...extra
	} as DatabaseMessage;
}

const t = (prompt_n: number, cache_n: number, predicted_n: number) => ({
	cache_n,
	predicted_n,
	prompt_n
});

/** an SSE body; `finish` null = no finish chunk, `done` false = no [DONE] */
function sse(
	content: string,
	o: {
		finish?: string | null;
		done?: boolean;
		toolCall?: boolean;
		timings?: object;
		stopType?: string;
	} = {}
): Response {
	const finish = o.finish === undefined ? 'stop' : o.finish;
	const call = { function: { arguments: '{}', name: 'x' }, id: 'c', index: 0, type: 'function' };
	const chunks = [
		`data: ${JSON.stringify({ choices: [{ delta: { content } }] })}\n\n`,
		o.toolCall
			? `data: ${JSON.stringify({ choices: [{ delta: { tool_calls: [call] } }] })}\n\n`
			: '',
		finish || o.timings
			? `data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: finish, ...(o.stopType ? { stop_type: o.stopType } : {}) }], timings: o.timings })}\n\n`
			: '',
		o.done === false ? '' : 'data: [DONE]\n\n'
	];

	return new Response(chunks.join(''), { headers: { 'Content-Type': 'text/event-stream' } });
}

// ── a fake database + the conversation store over it ───────────────────────────────────────────

type Respond = (body: Record<string, unknown>, n: number, url: string) => Response | Promise<Response>;

function harness(
	nCtx: number,
	rows: DatabaseMessage[],
	conv: DatabaseConversation,
	respond: Respond
) {
	const convs = new Map<string, DatabaseConversation>([[conv.id, structuredClone(conv)]]);
	const root = {
		...msg(MessageRole.SYSTEM, ''),
		convId: conv.id,
		id: 'root',
		type: 'root'
	} as DatabaseMessage;
	const db = new Map<string, DatabaseMessage>(
		[root, ...rows].map((m) => [m.id, structuredClone(m)])
	);
	const bodies: Record<string, unknown>[] = [];
	const urls: string[] = [];

	let nextId = 0;

	const pathOf = (convId: string) =>
		(
			filterByLeafNodeId(
				[...db.values()].filter((m) => m.convId === convId),
				convs.get(convId)!.currNode!,
				false
			) as DatabaseMessage[]
		).filter((m) => m.type !== 'root');

	vi.spyOn(DatabaseService, 'getConversation').mockImplementation(async (id) =>
		structuredClone(convs.get(id))
	);
	vi.spyOn(DatabaseService, 'getMessage').mockImplementation(async (id) =>
		db.has(id) ? structuredClone(db.get(id)) : undefined
	);
	vi.spyOn(DatabaseService, 'getConversationMessages').mockImplementation(async (id) =>
		[...db.values()].filter((m) => m.convId === id).map((m) => structuredClone(m))
	);
	vi.spyOn(DatabaseService, 'createConversation').mockImplementation(async (name, fields) => {
		const c = { currNode: '', id: `conv-${++nextId}`, lastModified: 1, name, ...fields };

		convs.set(c.id, c as DatabaseConversation);

		return c as DatabaseConversation;
	});
	vi.spyOn(DatabaseService, 'createRootMessage').mockImplementation(async (convId) => {
		const id = `root-${++nextId}`;

		db.set(id, { ...msg(MessageRole.SYSTEM, ''), convId, id, type: 'root' } as DatabaseMessage);

		return id;
	});
	vi.spyOn(DatabaseService, 'createSystemMessage').mockImplementation(
		async (convId, content, parent) => {
			const m = { ...msg(MessageRole.SYSTEM, content), convId, id: `s-${++nextId}`, parent };

			db.set(m.id, m);

			return m;
		}
	);
	vi.spyOn(DatabaseService, 'createMessageBranch').mockImplementation(async (m, parent) => {
		const created = { ...(m as DatabaseMessage), id: `n-${++nextId}`, parent };

		db.set(created.id, structuredClone(created));
		convs.get(created.convId)!.currNode = created.id;

		return created;
	});
	vi.spyOn(DatabaseService, 'updateConversation').mockImplementation(async (id, updates) => {
		convs.set(id, { ...convs.get(id)!, ...updates });
	});
	vi.spyOn(DatabaseService, 'updateMessage').mockImplementation(async (id, updates) => {
		const row = db.get(id);

		if (row) db.set(id, structuredClone({ ...row, ...updates }));
	});
	vi.spyOn(DatabaseService, 'updateCurrentNode').mockResolvedValue();
	vi.spyOn(conversationsStore, 'loadConversations').mockResolvedValue();
	vi.spyOn(conversationsStore, 'loadConversation').mockImplementation(async (id) => {
		conversationsStore.activeConversation = structuredClone(convs.get(id)!);
		conversationsStore.activeMessages = pathOf(id).map((m) => structuredClone(m));

		return true;
	});
	vi.spyOn(modelsStore.props, 'getModelContextSize').mockReturnValue(nCtx);
	vi.spyOn(modelsStore, 'activeModelId', 'get').mockReturnValue('m');
	vi.spyOn(agenticStore, 'getConfig').mockReturnValue({ enabled: false } as never);
	vi.spyOn(agenticStore, 'runAgenticFlow').mockResolvedValue({ handled: false });

	vi.stubGlobal(
		'fetch',
		vi.fn(async (url: string, init?: RequestInit) => {
			const body = JSON.parse(String(init?.body ?? '{}'));

			urls.push(String(url));
			bodies.push(body);

			return respond(body, bodies.length, String(url));
		})
	);

	conversationsStore.activeConversation = structuredClone(conv);
	conversationsStore.activeMessages = rows.map((m) => structuredClone(m));

	return { bodies, convs, db, pathOf, urls };
}

function cleanup() {
	vi.restoreAllMocks();
	vi.unstubAllGlobals();
	conversationsStore.activeConversation = null;
	conversationsStore.activeMessages = [];
	conversationsStore.conversations = [];
	chatStore.setChatLoading('c1', false);
	chatStore.clearChatStreaming('c1');
	clearImEndCacheForTest();
}

function setConfig(o: Record<string, unknown> = {}) {
	settingsStore.config = {
		...settingsStore.config,
		autoCompact: true,
		compactSummaryPrompt: '',
		compactSummaryTokens: 1000,
		compactTailTokens: 30,
		customJson: '{"tag":"w1"}',
		max_tokens: -1,
		...o
	};
}

// ── pure rules ─────────────────────────────────────────────────────────────────────────────────

describe('W1.2 derived budget (the pi rules)', () => {
	it('reserve = summary + instruction + slack (10 % of used, min 2048); pre-turn = reserve + 32768', () => {
		const p = { summaryPrompt: 'Summarize in {{MAX_TOKENS}}.', summaryTokens: 8192 };
		const big = contextBudget({ ...p, nCtx: 1048576, used: 500000 });
		const instr = Math.ceil('Summarize in 8192.'.length / 3) + 16;

		expect(big).toEqual({
			instructionTokens: instr,
			preTurnMin: 8192 + instr + 50000 + 32768,
			reserve: 8192 + instr + 50000,
			slackTokens: 50000,
			summaryTokens: 8192
		});
		// the 2048 slack floor
		expect(contextBudget({ ...p, nCtx: 524288, used: 1000 }).slackTokens).toBe(2048);
		// small contexts: summary <= n_ctx / 8, slack floor n_ctx / 16, reply room n_ctx / 4
		const small = contextBudget({ ...p, nCtx: 16384, used: 1000 });

		expect(small.summaryTokens).toBe(2048);
		expect(small.slackTokens).toBe(1024);
		expect(small.preTurnMin - small.reserve).toBe(4096);
	});

	it('rule 1: a user turn compacts first below the pre-turn minimum', () => {
		expect(shouldCompactBeforeTurn({ nCtx: 524288, preTurnMin: 81920, used: 442000 })).toBe(false);
		expect(shouldCompactBeforeTurn({ nCtx: 524288, preTurnMin: 81920, used: 442369 })).toBe(true);
		expect(
			shouldCompactBeforeTurn({ nCtx: 524288, pending: 500, preTurnMin: 81920, used: 442000 })
		).toBe(true);
		expect(shouldCompactBeforeTurn({ nCtx: null, preTurnMin: 81920, used: 999999 })).toBe(false);
	});

	it('reply cap = min(configured, n_ctx - used - reserve), floor 1', () => {
		expect(replyTokenCap({ nCtx: 10000, reserve: 2000, used: 5000 })).toBe(3000);
		expect(replyTokenCap({ configured: 1000, nCtx: 10000, reserve: 2000, used: 5000 })).toBe(1000);
		expect(replyTokenCap({ nCtx: null, reserve: 2000, used: 5000 })).toBeUndefined();
		expect(replyTokenCap({ nCtx: 10000, reserve: 2000, used: 9000 })).toBe(1);
	});

	it('a summary length below the 512 minimum is unusable', () => {
		expect(summaryLengthUsable(512)).toBe(true);
		expect(summaryLengthUsable(511)).toBe(false);
	});

	it("measures with the server's count and estimates what followed it (+10 %)", () => {
		const a = msg(MessageRole.ASSISTANT, 'x', { timings: t(100, 900, 50) });
		const u = msg(MessageRole.USER, 'y'.repeat(300));

		expect(measureContextUsage([a], 2000)).toEqual({ full: false, measured: 1050, used: 1050 });
		expect(measureContextUsage([a, u], 2000).used).toBe(1050 + Math.ceil((100 + 8) * 1.1));
		expect(measureContextUsage([a], 1051).full).toBe(true);
	});

	it('names a continuation', () => {
		expect(compactedConversationName('Plan')).toBe('Plan (cont.)');
		expect(compactedConversationName('Plan (cont.)')).toBe('Plan (cont. 2)');
		expect(compactedConversationName('Plan (cont. 2)')).toBe('Plan (cont. 3)');
	});
});

describe('summary request plan', () => {
	const sys = msg(MessageRole.SYSTEM, 'be brief');
	const u1 = msg(MessageRole.USER, 'q1');
	const a1 = msg(MessageRole.ASSISTANT, 'r1', { timings: t(10, 0, 990) });
	const u2 = msg(MessageRole.USER, 'q2');
	const plan = (messages: DatabaseMessage[], extra: Record<string, unknown> = {}) =>
		planSummaryRequest({
			instructionTokens: 100,
			messages,
			nCtx: 10000,
			summaryTokens: 1900,
			...extra
		});

	it('sends the whole conversation when the summary fits', () => {
		const a2 = msg(MessageRole.ASSISTANT, 'r2', { timings: t(20, 1000, 2000) });

		expect(plan([sys, u1, a1, u2, a2])).toEqual({
			cut: false,
			keep: 5,
			maxTokens: 1900,
			promptTokens: 3020
		});
	});

	it('the 100 %-full path: cut before the truncated reply at its measured prompt size', () => {
		const a2 = msg(MessageRole.ASSISTANT, 'r2 ...', { timings: t(20, 1000, 8979) });

		expect(plan([sys, u1, a1, u2, a2])).toEqual({
			cut: true,
			keep: 4,
			maxTokens: 1900,
			promptTokens: 1020
		});
	});

	it('rule 2: a partial reply is always left out of the summary request', () => {
		const a2 = msg(MessageRole.ASSISTANT, 'partial', { timings: t(20, 1000, 500) });

		expect(plan([sys, u1, a1, u2, a2], { cutBeforeLast: true })).toMatchObject({
			cut: true,
			keep: 4
		});
	});

	it('skips a non-prefix measurement (the first message of an agentic flow)', () => {
		const flowFirst = msg(MessageRole.ASSISTANT, '', { timings: t(9000, 500, 400) });
		const tool = msg(MessageRole.TOOL, 'out');
		const flowLast = msg(MessageRole.ASSISTANT, 'done', { timings: t(9000, 500, 499) });

		expect(plan([sys, u1, a1, u2, flowFirst, tool, flowLast])).toMatchObject({
			cut: true,
			keep: 2,
			promptTokens: 10
		});
	});

	it('null when no point leaves room, or the summary length is below the minimum', () => {
		const a2 = msg(MessageRole.ASSISTANT, 'r2', { timings: t(9900, 0, 99) });

		expect(plan([u2, a2])).toBeNull();
		expect(plan([u1, a1], { nCtx: 100000, summaryTokens: 400 })).toBeNull();
	});
});

describe('W1.2 token-based tail', () => {
	const u1 = msg(MessageRole.USER, 'a'.repeat(300));
	const call = msg(MessageRole.ASSISTANT, '', { toolCalls: '[{"id":"1"}]' });
	const tool1 = msg(MessageRole.TOOL, 'r'.repeat(250));
	const fin = msg(MessageRole.ASSISTANT, 'done');
	const body = [u1, call, tool1, fin];
	const cost = body.map(estimateMessageTokens);

	it('keeps the newest whole messages that fit the token budget', () => {
		expect(
			selectTailMessages(
				body,
				cost.reduce((a, b) => a + b, 0)
			)
		).toEqual(body);
		expect(selectTailMessages(body, cost[1] + cost[2] + cost[3])).toEqual([call, tool1, fin]);
		expect(selectTailMessages(body, 0)).toEqual([]);
	});

	it('never starts with a tool result', () => {
		expect(selectTailMessages(body, cost[2] + cost[3])).toEqual([fin]);
	});

	it('the budget is at most a quarter of the context and what the new chat has left', () => {
		expect(
			tailTokenBudget({ headTokens: 100, nCtx: 8192, reserve: 6144, summaryTokens: 1000 })
		).toBe(8192 - 6144 - 1000 - 100 - 256);
		expect(
			tailTokenBudget({ headTokens: 0, nCtx: 100000, reserve: 6144, summaryTokens: 2000 })
		).toBe(25000);
		expect(tailTokenBudget({ headTokens: 0, nCtx: 4000, reserve: 3900, summaryTokens: 500 })).toBe(
			0
		);
	});
});

describe('rule 3: a reply cut mid-sentence', () => {
	const body =
		'Here is the change to the config loader and why it is needed.\n\n```ts\nconst a = 1;\n```\n\n';
	const long = 'This explains the change in detail and lists every option considered. '.repeat(5);

	it('does not flag the 2026-11-04 incident tail (short fragment, see comment)', () => {
		// documented NON-trigger: a short mid-word fragment needs a server-side signal, not a
		// dictionary - rule 3 judges only long last lines (user ruling: no fragment heuristic)
		expect(unfinishedTail(body + 'Один ос')).toBeNull();
		expect(unfinishedTail(long + '\n\n```\nok\n```\n\nОдин ос')).toBeNull();
	});

	it('flags a long prose last line ending in a letter or a comma', () => {
		expect(unfinishedTail(long + '\n\nThe next step is to update the')).toBe('ends mid-sentence');
		expect(unfinishedTail(long + '\n\nAfter that, and once the build passes,')).toBe(
			'ends mid-sentence'
		);
		expect(unfinishedTail(long + '\n\nUse `npm test` to verify the')).toBe('ends mid-sentence');
		// CJK prose has no spaces: a long line still counts
		expect(
			unfinishedTail(long + '\n\n' + '这是一个很长的中文句子用来测试没有空格的情况'.repeat(3))
		).toBe('ends mid-sentence');
	});

	it('scans only the reply tail (200k chars stay fast)', () => {
		const huge =
			'Many words in a long reply body. '.repeat(6000) + '\n\nThe next step is to update the';
		const t0 = performance.now();

		expect(unfinishedTail(huge)).toBe('ends mid-sentence');
		expect(performance.now() - t0).toBeLessThan(200);
	});

	it('leaves finished or non-prose endings alone', () => {
		for (const tail of [
			'That is all.',
			'Does that work?',
			'Готово!',
			'Wait for it…',
			'see the note (below)',
			'Квоты «как есть»',
			'He said "done"',
			'All green 🎉',
			'Total cost is 42',
			'All done',
			'No further changes needed',
			'Status | All green',
			'- Allowed values:\n  red, green,',
			'## Next steps for the whole team to look at now',
			'| a | b and a long cell that goes on and on and on',
			'- remaining item text that is long enough to count as prose',
			'1. remaining item text that is long enough to count as prose',
			'> quoted line text that is long enough to count as prose here',
			'<details open class="something long enough to count here"',
			'See the docs at https://example.com/path',
			'const value = compute(a, b) + another(c, d) + more(e)',
			'    indented code line here that is long enough to count',
			'Cheers',
			'Use `npm run build` and `npm test`',
			'so run `npm test`',
			'这是一个很长的中文句子用来测试没有空格的情况。'
		]) {
			// a long body: the short-reply ':' / table / list rules stay out of the way
			expect(unfinishedTail(long + '\n\n' + tail), tail).toBeNull();
		}

		// a short ack right after a code block is not a fragment
		expect(unfinishedTail(body + 'All done')).toBeNull();
		expect(unfinishedTail(body + 'Done, see the fix')).toBeNull();
		expect(unfinishedTail(body + 'That is it for now')).toBeNull();
		expect(unfinishedTail(body + 'ос')).toBeNull();
		// a real 1-2-letter last word after a fence is a complete ack, not a fragment
		expect(unfinishedTail(body + "That's it")).toBeNull();
		expect(unfinishedTail(body + 'That is it')).toBeNull();
		expect(unfinishedTail(body + 'Готово, всё ок')).toBeNull();
		// a lazy list continuation directly under a list item
		expect(
			unfinishedTail(long + '\n\n- Run the tests and\ncheck that all of them pass now and then')
		).toBeNull();
		// ...but after a blank line it is prose again
		expect(
			unfinishedTail(long + '\n\n- Run the tests.\n\nThen check that all of them pass now and then')
		).toBe('ends mid-sentence');
		expect(unfinishedTail('Yes')).toBeNull();
		expect(unfinishedTail('The answer is no')).toBeNull();
		expect(unfinishedTail('Use the second option')).toBeNull();
	});
});

describe('manual Continue: echo-aware join (settleContinuation)', () => {
	const partial = 'Here is the plan.\n\n```\nx\n```\n\nОдин ос';

	it('drops an echoed prefill before the new text', () => {
		expect(settleContinuation(partial, partial + 'новной шаг.', true)).toEqual({
			mismatch: false,
			text: partial + 'новной шаг.'
		});
		// whitespace-normalised echo
		expect(settleContinuation(partial, partial.replace('\n\n', '\n') + 'новной', true).text).toBe(
			partial + 'новной'
		);
	});

	it('keeps the partial while the echo is still in progress (abort mid-echo)', () => {
		expect(settleContinuation(partial, partial.slice(0, 12), false)).toEqual({
			mismatch: false,
			text: partial
		});
		expect(settleContinuation(partial, '', true).text).toBe(partial);
	});

	it('flags a completed stream that ended inside the echo (a repeated table row is ambiguous)', () => {
		const table = '| item | value |\n| --- | --- |\n| item | value |\n';
		const row = '| item | value |\n';

		expect(settleContinuation(table, row, true)).toEqual({
			endedInEcho: true,
			mismatch: true,
			text: table
		});
		expect(settleContinuation(partial, partial.slice(0, 20), true).mismatch).toBe(true);
		// mid-stream the same prefix is just an echo in progress
		expect(settleContinuation(table, row, false)).toEqual({ mismatch: false, text: table });

		// shared by the manual Continue and the auto-continuation paths
		const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
		const parts = settleContinuationParts(
			{ content: table, reasoning: '' },
			{ content: row, reasoning: '' },
			true,
			'm1'
		);

		expect(parts).toEqual({ content: table, mismatch: true, reasoning: '' });
		expect(String(warn.mock.calls[0]?.[0])).toContain('ended inside the echoed prefill');
		warn.mockRestore();
	});

	it('appends a short genuine continuation at completion even when it prefixes the partial', () => {
		const p = 'Here is the plan. The';

		expect(settleContinuation(p, 'Here', true)).toEqual({ mismatch: false, text: p + 'Here' });
		// while the stream is still incomplete it may be an echo start: keep the partial
		expect(settleContinuation(p, 'Here', false).text).toBe(p);
	});

	it('joins verbatim without an echo, and flags a diverging echo', () => {
		expect(settleContinuation(partial, 'новной шаг.', true)).toEqual({
			mismatch: false,
			text: partial + 'новной шаг.'
		});
		expect(settleContinuation('', 'fresh', true)).toEqual({ mismatch: false, text: 'fresh' });
		expect(settleContinuation(partial, 'Here is the plan.\n\nDifferent text', true).mismatch).toBe(
			true
		);
	});
});

describe('rule 3: the unfinished-reply detector (pi cases)', () => {
	it('flags unfinished tails', () => {
		expect(unfinishedTail('Here is the fix:\n\n```ts\nconst a = 1;\n')).toBe('unclosed code fence');
		expect(unfinishedTail('x '.repeat(2000) + '\n```py\nprint(1)')).toBe('unclosed code fence');
		expect(unfinishedTail("Now I'll update the file:")).not.toBeNull();
		expect(unfinishedTail('Сейчас обновлю файл:')).not.toBeNull();
		expect(unfinishedTail('The result is —')).not.toBeNull();
		expect(unfinishedTail('| a | b |\n|---|---|\n| 1 | 2')).not.toBeNull();
		expect(unfinishedTail('Steps:\n1. build\n2.')).not.toBeNull();
		expect(unfinishedTail('Plan\n- ')).not.toBeNull();
	});

	it('leaves legitimate endings alone (a long reply ending in ":" is prose)', () => {
		const prose = 'This explains the trade-off in detail and lists the options considered. '.repeat(
			4
		);

		expect(unfinishedTail(prose + 'Two things remain for the user to decide:')).toBeNull();
		expect(unfinishedTail('Done.')).toBeNull();
		expect(unfinishedTail('Done — all green.')).toBeNull();
		expect(unfinishedTail('```ts\nconst a = 1;\n```\nThat is all.')).toBeNull();
		expect(unfinishedTail('Ratio is 3:4.')).toBeNull();
		expect(unfinishedTail('See 10:30')).toBeNull();
		expect(unfinishedTail('| a | b |\n|---|---|\n| 1 | 2 |')).toBeNull();
		expect(unfinishedTail('')).toBeNull();
	});

	it('joins with an overlap check', () => {
		const A = 'function sub(a, b) {\n  return a';

		expect(joinWithOverlap(A, ' - b;\n}\n')).toEqual({ overlap: 0, text: A + ' - b;\n}\n' });

		const rep = joinWithOverlap(A, 'function sub(a, b) {\n  return a - b;\n}\n');

		expect(rep.overlap).toBeGreaterThanOrEqual(24);
		expect(rep.text).toBe(A + ' - b;\n}\n');
		expect(joinWithOverlap('ab', 'abc').overlap).toBe(0);
	});
});

describe('W1.2 settings: per-chat overrides and migration', () => {
	afterEach(cleanup);

	const global = {
		autoCompact: true,
		compactSummaryPrompt: 'GLOBAL',
		compactSummaryTokens: 8192,
		compactTailTokens: 16384
	};

	it('defaults: summary 8192, tail 16384', () => {
		expect(resolveContextReserveConfig({}, undefined)).toMatchObject({
			autoCompact: true,
			summaryTokens: 8192,
			tailTokens: 16384
		});
	});

	it('each field of the chat overrides its global setting; invalid values fall back', () => {
		expect(
			resolveContextReserveConfig(global, {
				autoCompact: false,
				summaryPrompt: 'MINE',
				tailTokens: 0
			})
		).toEqual({ autoCompact: false, summaryPrompt: 'MINE', summaryTokens: 8192, tailTokens: 0 });
		expect(
			resolveContextReserveConfig(global, { summaryPrompt: ' ', summaryTokens: 0 })
		).toMatchObject({ summaryPrompt: 'GLOBAL', summaryTokens: 8192 });
	});

	it('migration: an old reserve / keepMessages is ignored, reported, dropped on save', () => {
		const old = { keepMessages: 2, reserve: 3000, summaryPrompt: 'MINE' };

		expect(resolveContextReserveConfig(global, old)).toEqual({
			autoCompact: true,
			summaryPrompt: 'MINE',
			summaryTokens: 8192,
			tailTokens: 16384
		});
		expect(legacyContextFields(global, old)).toEqual(['reserve', 'messages kept']);
		expect(legacyContextFields({ ...global, contextReserveTokens: 6144 }, undefined)).toEqual([
			'reserve'
		]);
		expect(legacyContextFields(global, undefined)).toEqual([]);
		expect(normalizeContextOverrides(old)).toEqual({ summaryPrompt: 'MINE' });
		expect(normalizeContextOverrides({ reserve: 1 })).toBeUndefined();
	});

	it('the store resolves the active chat and listed chats', () => {
		settingsStore.config = { ...settingsStore.config, ...global };
		conversationsStore.activeConversation = {
			contextSettings: { summaryTokens: 111 },
			currNode: null,
			id: 'act',
			lastModified: 0,
			name: 'a'
		};
		conversationsStore.conversations = [
			{
				contextSettings: { tailTokens: 9 },
				currNode: null,
				id: 'other',
				lastModified: 0,
				name: 'o'
			}
		];

		expect(conversationsStore.getContextConfig('act').summaryTokens).toBe(111);
		expect(conversationsStore.getContextConfig('other')).toMatchObject({
			summaryTokens: 8192,
			tailTokens: 9
		});
		expect(conversationsStore.getContextConfig('nope').tailTokens).toBe(16384);
	});
});

// ── compaction against the cached prompt ───────────────────────────────────────────────────────

describe('W1: compaction against the cached prompt', () => {
	afterEach(cleanup);

	const N_CTX = 20000;
	const conv = { currNode: 'a2', id: 'c1', lastModified: 0, name: 'Plan' } as DatabaseConversation;

	function rowsOf(full: boolean): DatabaseMessage[] {
		return [
			{ ...msg(MessageRole.SYSTEM, 'be brief'), id: 'sys', parent: 'root' },
			{ ...msg(MessageRole.USER, 'question one'), id: 'u1', parent: 'sys' },
			{
				...msg(MessageRole.ASSISTANT, 'answer one', { timings: t(30, 0, 970) }),
				id: 'a1',
				parent: 'u1'
			},
			{ ...msg(MessageRole.USER, 'question two'), id: 'u2', parent: 'a1' },
			{
				...msg(MessageRole.ASSISTANT, 'answer two', {
					timings: full ? t(20, 1000, N_CTX - 1021) : t(20, 1000, 9000)
				}),
				id: 'a2',
				parent: 'u2'
			}
		];
	}

	async function scenario(
		full: boolean,
		o: {
			contextSettings?: DatabaseConversation['contextSettings'];
			summary?: () => Response;
			config?: Record<string, unknown>;
		} = {}
	) {
		setConfig(o.config);

		const rows = rowsOf(full);
		const h = harness(N_CTX, rows, { ...conv, contextSettings: o.contextSettings }, (_b, n) =>
			n === 1 && o.summary ? o.summary() : sse(n === 1 ? SUMMARY : 'reply')
		);
		const result = await chatStore.compactConversation('c1');

		return { ...h, result, rows };
	}

	it('the summary request = the next turn with an instruction instead of the user message', async () => {
		const { bodies, convs, pathOf, result, rows } = await scenario(false);

		expect(result).toEqual({ convId: 'conv-1', partialId: undefined });

		// the next real turn of the old conversation, as the chat store sends it
		conversationsStore.activeConversation = structuredClone({ ...conv });
		conversationsStore.activeMessages = rows;

		const userNew = { ...msg(MessageRole.USER, 'question three'), id: 'u3', parent: 'a2' };
		const assistantNew = { ...msg(MessageRole.ASSISTANT, ''), id: 'a3', parent: 'u3' };

		await chatStore.streamChatCompletion([...rows, userNew], assistantNew);

		const [summary, next] = bodies;
		const sumMessages = summary.messages as Record<string, unknown>[];
		const rest = (b: Record<string, unknown>) => {
			const r = { ...b };

			for (const k of [
				'messages',
				'max_tokens',
				'thinking_budget_tokens',
				'reasoning_budget_tokens'
			]) {
				delete r[k];
			}

			return r;
		};

		expect(sumMessages.slice(0, -1)).toEqual((next.messages as unknown[]).slice(0, -1));
		expect(String(sumMessages.at(-1)!.content)).toContain('continuation summary');
		expect(rest(summary)).toEqual(rest(next));
		expect(summary).toMatchObject({ max_tokens: 1000, stream: true, tag: 'w1' });
		expect(summary.thinking_budget_tokens).toBe(250);

		// the next reply is capped at n_ctx - used - derived reserve, thinking <= half
		const used = 10020 + Math.ceil((Math.ceil('question three'.length / 3) + 8) * 1.1);
		const { reserve } = contextBudget({
			nCtx: N_CTX,
			summaryPrompt: CONTEXT_RESERVE.DEFAULT_SUMMARY_PROMPT,
			summaryTokens: 1000,
			used
		});

		expect(next.max_tokens).toBe(N_CTX - used - reserve);
		expect(next.thinking_budget_tokens).toBe(Math.floor((next.max_tokens as number) / 2));

		// system, summary note, the tail (30 tokens = the last 2 messages); linked, the old one kept
		expect(convs.get('conv-1')).toMatchObject({
			compactedFromConversationId: 'c1',
			name: 'Plan (cont.)'
		});
		expect(convs.get('c1')).toMatchObject({ compactedIntoConversationId: 'conv-1' });

		const path = pathOf('conv-1');

		expect(path.map((m) => [m.role, m.content.slice(0, 20)])).toEqual([
			['system', 'be brief'],
			['assistant', 'Summary of the earli'],
			['user', 'question two'],
			['assistant', 'answer two']
		]);
		expect(path[1].content).toContain('SUMMARY TEXT');
		expect(path[3].timings).toBeUndefined();
	}, 60000);

	it('the 100 %-full path drops the truncated reply from the summary request', async () => {
		const { bodies } = await scenario(true);
		const sumMessages = bodies[0].messages as Record<string, unknown>[];

		expect(sumMessages.map((m) => m.role)).toEqual(['system', 'user', 'assistant', 'user', 'user']);
		expect(sumMessages[3]).toMatchObject({ content: 'question two' });
	}, 60000);

	it("a chat's own instruction, summary length and tail; the continuation inherits them", async () => {
		const own = {
			summaryPrompt: 'CHAT RULE: summarize in {{MAX_TOKENS}}',
			summaryTokens: 2400,
			tailTokens: 15
		};
		const { bodies, convs, pathOf } = await scenario(false, { contextSettings: own });
		const last = (bodies[0].messages as Record<string, unknown>[]).at(-1)!;

		expect(String(last.content)).toBe('CHAT RULE: summarize in 2400');
		expect(bodies[0].max_tokens).toBe(2400);
		expect(convs.get('conv-1')!.contextSettings).toEqual(own);
		expect(pathOf('conv-1').map((m) => m.content.slice(0, 10))).toEqual([
			'be brief',
			'Summary of',
			'answer two'
		]);
	}, 60000);

	it('sol #3: custom JSON cannot lift the summary ceilings (all aliases)', async () => {
		const { bodies } = await scenario(false, {
			config: {
				customJson:
					'{"max_tokens":-1,"n_predict":99999,"max_completion_tokens":50000,"reasoning_budget_tokens":8192}'
			}
		});

		expect(bodies[0]).toMatchObject({
			max_tokens: 1000,
			reasoning_budget_tokens: 250,
			thinking_budget_tokens: 250
		});
		expect(bodies[0].n_predict).toBeUndefined();
		expect(bodies[0].max_completion_tokens).toBeUndefined();
	}, 60000);

	it('sol #4: a tool-call answer, a length-truncated or unfinished stream is no summary', async () => {
		const cases: [() => Response, RegExp][] = [
			[() => sse(SUMMARY, { finish: 'tool_calls', toolCall: true }), /tool call/],
			[() => sse(SUMMARY, { finish: 'length' }), /length limit/],
			[() => sse(SUMMARY, { done: false, finish: null }), /before completion/],
			[() => sse('ok'), /too short/]
		];

		for (const [summary, why] of cases) {
			const { convs, result } = await scenario(false, { summary });

			expect(result).toMatchObject({ error: expect.stringMatching(why) });
			expect(convs.size).toBe(1);
			expect(convs.get('c1')!.compactedIntoConversationId).toBeUndefined();
			cleanup();
		}
	}, 60000);

	it('a summary length below the minimum is refused before any request', async () => {
		const { bodies, result } = await scenario(false, { config: { compactSummaryTokens: 400 } });

		expect(result).toMatchObject({ error: expect.stringMatching(/raise the summary length/) });
		expect(bodies).toHaveLength(0);
	}, 60000);
});

// ── rules 2 / 3 end to end ─────────────────────────────────────────────────────────────────────

describe('W1.2 rule 2: a reply cut by the reserve cap is compacted and continued', () => {
	afterEach(cleanup);

	const N_CTX = 20000;
	const PARTIAL = 'Step 1 is done. Now the long part of the answer continues here and';
	const conv = { currNode: 'a2', id: 'c1', lastModified: 0, name: 'L' } as DatabaseConversation;

	function rows(): DatabaseMessage[] {
		return [
			{ ...msg(MessageRole.SYSTEM, 'be brief'), id: 'sys', parent: 'root' },
			{ ...msg(MessageRole.USER, 'question one'), id: 'u1', parent: 'sys' },
			{
				...msg(MessageRole.ASSISTANT, 'answer one', { timings: t(30, 0, 970) }),
				id: 'a1',
				parent: 'u1'
			},
			{ ...msg(MessageRole.USER, 'write it all'), id: 'u2', parent: 'a1' },
			{
				...msg(MessageRole.ASSISTANT, PARTIAL, { timings: t(20, 1000, 15000) }),
				id: 'a2',
				parent: 'u2'
			}
		];
	}

	it('new chat = system + summary + tail + the partial; continued from the stop point, joined', async () => {
		setConfig();

		const h = harness(N_CTX, rows(), conv, (_b, n) =>
			n === 1 ? sse(SUMMARY) : sse(' finishes the answer.', { timings: t(5, 600, 9) })
		);

		await chatStore.afterReply('c1', 'a2', { byReserve: true, finish: 'length', toolCalls: false });

		const [summary, cont] = h.bodies;
		const sumMsgs = summary.messages as Record<string, unknown>[];

		// the partial is not summarised
		expect(sumMsgs.map((m) => m.role)).toEqual(['system', 'user', 'assistant', 'user', 'user']);
		expect(JSON.stringify(sumMsgs)).not.toContain('Step 1 is done');

		const path = h.pathOf('conv-1');

		expect(path[1].content).toContain(CONTEXT_RESERVE.PARTIAL_NOTE);
		expect(path.at(-2)).toMatchObject({ content: 'write it all', role: 'user' });
		expect(path.at(-1)).toMatchObject({
			// joined verbatim: the server continued exactly after the partial
			content: PARTIAL + ' finishes the answer.',
			role: 'assistant'
		});
		expect(path.at(-1)!.replyNote).toBeUndefined();
		// the continuation request: the new chat with the partial as the final assistant message
		expect(cont).toMatchObject({ add_generation_prompt: false, continue_final_message: true });
		expect((cont.messages as Record<string, unknown>[]).at(-1)).toMatchObject({
			content: PARTIAL,
			role: 'assistant'
		});
	}, 60000);

	it('still cut after 2 continuations: the message is marked truncated', async () => {
		setConfig();

		const h = harness(N_CTX, rows(), conv, (b) =>
			(b.messages as Record<string, unknown>[]).at(-1)?.role === 'user'
				? sse(SUMMARY)
				: sse(' more', { finish: 'length', timings: t(5, 600, 9) })
		);

		await chatStore.afterReply('c1', 'a2', { byReserve: true, finish: 'length', toolCalls: false });

		// 2 x (summary + continuation)
		expect(h.bodies).toHaveLength(4);

		const second = [...h.convs.values()].find((c) => c.compactedFromConversationId === 'conv-1')!;
		const last = h.pathOf(second.id).at(-1)!;

		expect(last.replyNote).toMatch(/reply truncated: still cut/);
		expect(last.content).toBe(PARTIAL + ' more more');
	}, 60000);

	it('the compacted copy of the partial keeps its drift-guard state (one retry per message)', async () => {
		setConfig();

		const state = { note: 'cut at a duplicate </think>; continued', retried: true };
		const r = rows();

		r[4] = { ...r[4], driftGuard: state };

		const h = harness(N_CTX, r, conv, (_b, n) =>
			n === 1 ? sse(SUMMARY) : sse(' finishes the answer.', { timings: t(5, 600, 9) })
		);

		await chatStore.afterReply('c1', 'a2', { byReserve: true, finish: 'length', toolCalls: false });

		expect(h.pathOf('conv-1').at(-1)!.driftGuard).toEqual(state);
	}, 60000);

	it('a `length` stop at the configured max_tokens (not our cap) is left alone', async () => {
		setConfig();

		const h = harness(N_CTX, rows(), conv, () => sse(SUMMARY));

		await chatStore.afterReply('c1', 'a2', {
			byReserve: false,
			finish: 'length',
			toolCalls: false
		});
		expect(h.bodies).toHaveLength(0);
	});
});

describe('W1.2 rule 3: the unfinished-reply guard', () => {
	afterEach(cleanup);

	function setup(reply: string, respond: Respond) {
		setConfig();

		return harness(
			100000,
			[
				{ ...msg(MessageRole.USER, 'fix it'), id: 'u1', parent: 'root' },
				{
					...msg(MessageRole.ASSISTANT, reply, { timings: t(10, 100, 12) }),
					id: 'a1',
					parent: 'u1'
				}
			],
			{ currNode: 'a1', id: 'c1', lastModified: 0, name: 'G' },
			respond
		);
	}

	const tokenize = () => new Response(JSON.stringify({ tokens: [248046] }));

	it('one continuation with -2.0 on <|im_end|>, joined', async () => {
		const h = setup("Now I'll update the file:", (_b, _n, url) =>
			url.includes('tokenize') ? tokenize() : sse('\n\n```ts\nconst x = 1;\n```\nDone.')
		);

		await chatStore.afterReply('c1', 'a1', { byReserve: true, finish: 'stop', toolCalls: false });

		expect(h.urls[0]).toContain('tokenize');
		expect(h.bodies[1].logit_bias).toEqual({ '248046': -2 });
		expect(h.bodies[1]).toMatchObject({ continue_final_message: true });
		expect(h.db.get('a1')!.content).toBe(
			"Now I'll update the file:\n\n```ts\nconst x = 1;\n```\nDone."
		);
		expect(h.db.get('a1')!.replyNote).toBeUndefined();
	}, 60000);

	it('<= 2 continuations; still unfinished = marked', async () => {
		const h = setup('First:', (_b, _n, url) =>
			url.includes('tokenize') ? tokenize() : sse(' and next:')
		);

		await chatStore.afterReply('c1', 'a1', { byReserve: true, finish: 'stop', toolCalls: false });

		expect(h.bodies.filter((b) => b.continue_final_message)).toHaveLength(2);
		expect(h.db.get('a1')!.replyNote).toMatch(/looks unfinished: short reply ending in ':'/);
	}, 60000);

	it('finished replies, tool-call replies and length stops are untouched', async () => {
		const h = setup('All done.', () => sse('x'));

		await chatStore.afterReply('c1', 'a1', { byReserve: true, finish: 'stop', toolCalls: false });
		await chatStore.afterReply('c1', 'a1', {
			byReserve: false,
			finish: 'length',
			toolCalls: false
		});
		await chatStore.afterReply('c1', 'a1', { byReserve: true, finish: 'stop', toolCalls: true });
		expect(h.bodies).toHaveLength(0);
	});
});

// ── drift guard (spec r2 S2): one content-phase continuation after a think_reenter stop ────────

describe('drift guard: think_reenter = one bounded content-phase continuation', () => {
	afterEach(cleanup);

	// rule 3 would flag this tail (no final punctuation): it must not fire for think_reenter
	const CUT = 'Ответ: функция готова.\n\nLet me also add the tests:';
	const REENTER = { byReserve: true, finish: 'stop', stopType: 'think_reenter', toolCalls: false };

	function setup(
		reply: string,
		respond: Respond,
		extra: Partial<DatabaseMessage> = {},
		cfg = {},
		nCtx = 100000
	) {
		setConfig(cfg);

		return harness(
			nCtx,
			[
				{ ...msg(MessageRole.USER, 'напиши функцию'), id: 'u1', parent: 'root' },
				{
					...msg(MessageRole.ASSISTANT, reply, {
						reasoningContent: 'thinking about it',
						timings: t(10, 100, 1000),
						...extra
					}),
					id: 'a1',
					parent: 'u1'
				}
			],
			{ currNode: 'a1', id: 'c1', lastModified: 0, name: 'D' },
			respond
		);
	}

	const continuations = (bodies: Record<string, unknown>[]) =>
		bodies.filter((b) => b.continue_final_message !== undefined);

	it('one request: explicit content phase, Instruct sampling, remaining budget, no rule 3', async () => {
		const h = setup(
			CUT,
			() => sse(' tests.', { timings: t(5, 600, 3) }),
			{},
			{
				customJson: '{"temperature":1.3,"top_p":0.99}'
			}
		);

		await chatStore.afterReply('c1', 'a1', { ...REENTER, generated: 1000, maxTokens: 4000 });

		expect(h.urls.some((u) => u.includes('tokenize'))).toBe(false);

		const [c] = continuations(h.bodies);

		expect(continuations(h.bodies)).toHaveLength(1);
		expect(c).toMatchObject({
			add_generation_prompt: false,
			continue_final_message: 'content',
			// 4000 - 1000 generated (predicted_n; the suppressed </think> is not counted)
			max_tokens: 3000,
			min_p: 0,
			presence_penalty: 1.5,
			repeat_penalty: 1.0,
			// the Instruct preset wins over the custom JSON for this request
			temperature: 0.7,
			top_k: 20,
			top_p: 0.8
		});
		expect(c.logit_bias).toBeUndefined();
		// history and reasoning kept: the prefill is the reply with its reasoning
		expect((c.messages as Record<string, unknown>[]).at(-1)).toMatchObject({
			content: CUT,
			reasoning_content: 'thinking about it',
			role: 'assistant'
		});
		expect(h.db.get('a1')).toMatchObject({
			content: CUT + ' tests.',
			driftGuard: { note: DRIFT_GUARD_NOTES.CONTINUED, retried: true },
			finishReason: 'stop'
		});
		expect(h.db.get('a1')!.stopType).toBeUndefined();
		expect(h.db.get('a1')!.replyNote).toBeUndefined();
	}, 60000);

	it('an empty content cut still continues the CONTENT (never AUTO into reasoning)', async () => {
		const h = setup('', () => sse('Ответ.', { timings: t(5, 600, 3) }));

		await chatStore.afterReply('c1', 'a1', { ...REENTER, generated: 1000, maxTokens: 4000 });

		const [c] = continuations(h.bodies);

		expect(c.continue_final_message).toBe('content');
		expect(h.db.get('a1')!.content).toBe('Ответ.');
	}, 60000);

	it('no budget left = no request (0 would mean unlimited), marked', async () => {
		const h = setup(CUT, () => sse('x'));

		await chatStore.afterReply('c1', 'a1', { ...REENTER, generated: 4000, maxTokens: 4000 });

		expect(h.bodies).toHaveLength(0);
		expect(h.db.get('a1')!.driftGuard).toEqual({
			note: DRIFT_GUARD_NOTES.SKIPPED('no output budget left'),
			retried: false
		});
	}, 60000);

	it('unlimited budget: bounded by the auto-continuation fallback', async () => {
		const h = setup(CUT, () => sse(' tests.', { timings: t(5, 600, 3) }));

		await chatStore.afterReply('c1', 'a1', { ...REENTER, generated: 1000 });

		const [c] = continuations(h.bodies);

		expect(c.max_tokens).toBeGreaterThan(0);
		expect(c.max_tokens).toBeLessThanOrEqual(CONTEXT_RESERVE.GUARD_MAX_TOKENS);
	}, 60000);

	it('one retry per message: a second think_reenter is kept as is, never retried', async () => {
		const h = setup(CUT, () => sse(' more', { stopType: 'think_reenter', timings: t(5, 600, 3) }));

		await chatStore.afterReply('c1', 'a1', { ...REENTER, generated: 1000, maxTokens: 4000 });

		expect(continuations(h.bodies)).toHaveLength(1);
		expect(h.db.get('a1')).toMatchObject({
			content: CUT + ' more',
			driftGuard: { note: DRIFT_GUARD_NOTES.CUT_AGAIN, retried: true },
			stopType: 'think_reenter'
		});

		// the same logical message reported again (e.g. a later rule path): no second request
		await chatStore.afterReply('c1', 'a1', { ...REENTER, generated: 3, maxTokens: 4000 });

		expect(continuations(h.bodies)).toHaveLength(1);
		expect(h.db.get('a1')!.driftGuard).toEqual({ note: DRIFT_GUARD_NOTES.AGAIN, retried: true });
	}, 60000);

	it('a continuation cut by length is marked "cut again: budget" and truncated, not "continued"', async () => {
		const h = setup(CUT, () => sse(' more', { finish: 'length', timings: t(5, 600, 3000) }));

		await chatStore.afterReply('c1', 'a1', { ...REENTER, generated: 1000, maxTokens: 4000 });

		// the shared budget ran out (not the reserve): no compaction, no further request
		expect(continuations(h.bodies)).toHaveLength(1);
		expect(h.bodies).toHaveLength(1);
		expect(h.db.get('a1')).toMatchObject({
			content: CUT + ' more',
			driftGuard: { note: DRIFT_GUARD_NOTES.CUT_BUDGET, retried: true },
			finishReason: 'length',
			replyNote: 'reply truncated: the drift-guard continuation reached the output limit'
		});
	}, 60000);

	it('a length cut under a BINDING reserve cap stops too: no compaction, no second continuation', async () => {
		// a small context: the reserve cap (not the 3000 remaining budget) sets max_tokens
		const h = setup(
			CUT,
			() => sse(' more', { finish: 'length', timings: t(5, 600, 500) }),
			{},
			{},
			5000
		);

		await chatStore.afterReply('c1', 'a1', { ...REENTER, generated: 1000, maxTokens: 4000 });

		expect(h.bodies).toHaveLength(1);
		expect(h.bodies[0].max_tokens as number).toBeLessThan(3000);
		expect(h.convs.size).toBe(1);
		expect(h.db.get('a1')).toMatchObject({
			driftGuard: { note: DRIFT_GUARD_NOTES.CUT_BUDGET, retried: true },
			replyNote: 'reply truncated: the drift-guard continuation reached the output limit'
		});
	}, 60000);

	it('an ordinary stop keeps rule 3 (unchanged)', async () => {
		const h = setup(CUT, (_b, _n, url) =>
			url.includes('tokenize') ? new Response(JSON.stringify({ tokens: [248046] })) : sse(' tests.')
		);

		await chatStore.afterReply('c1', 'a1', { byReserve: true, finish: 'stop', toolCalls: false });

		expect(h.urls[0]).toContain('tokenize');
		expect(continuations(h.bodies)[0]).toMatchObject({ continue_final_message: true });
		expect(h.db.get('a1')!.driftGuard).toBeUndefined();
	}, 60000);
});

// ── sol review hardening ───────────────────────────────────────────────────────────────────────

describe('W1 hardening (sol review)', () => {
	afterEach(cleanup);

	function setupFullChat(respond: Respond) {
		setConfig({ customJson: '' });

		return harness(
			10000,
			[
				{ ...msg(MessageRole.USER, 'q1'), id: 'u1', parent: 'root' },
				{
					...msg(MessageRole.ASSISTANT, 'r1', { timings: t(10, 5000, 3000) }),
					id: 'a1',
					parent: 'u1'
				}
			],
			{ currNode: 'a1', id: 'c1', lastModified: 0, name: 'A' },
			respond
		);
	}

	// [TAG_WEBUI_BUDGET] Keep unsent text and files together through compaction.
	for (const source of ['text', 'MCP']) {
		it('pending budget: stops once and keeps the draft after compaction with oversized ' + source, async () => {
			const h = setupFullChat(() => {
				chatStore.injectPendingMessage('c1', 'queued separately');

				return sse(SUMMARY);
			});
			const consume = vi.spyOn(mcpStore, 'consumeResourceAttachmentsAsExtras');
			const large = 'UNSENT'.repeat(10000);
			const pending = source === 'text' ? large : 'Read the resource';
			const resources = vi.spyOn(mcpResourceStore, 'toMessageExtras');
			if (source === 'MCP') resources.mockReturnValue([{ content: large } as never]);

			await chatStore.sendMessage(pending);

			expect(h.bodies).toHaveLength(1);
			expect(JSON.stringify(h.bodies[0])).not.toContain('UNSENT');
			expect(conversationsStore.activeConversation?.id).toBe('conv-1');
			expect(draftMessagesStore.getDraftMessage('conv-1').message).toBe(pending);
			expect(consume).not.toHaveBeenCalled();
			expect(chatStore.consumePendingMessage('conv-1')?.content).toBe('queued separately');
			expect(chatStore.compaction).toBeNull();
			expect(chatStore.isChatLoadingInternal('conv-1')).toBe(false);
			resources.mockReturnValue([]);
			expect(chatStore.sendGate('conv-1', 'short')).toBe('send');
			draftMessagesStore.clearDraftMessage('conv-1');
		});
	}

	it('pending budget: a fitting message reaches the continuation once', async () => {
		const h = setupFullChat((_b, n) => sse(n === 1 ? SUMMARY : 'reply'));
		await chatStore.sendMessage('FITTING');

		expect(h.bodies).toHaveLength(2);
		expect(JSON.stringify(h.bodies[0])).not.toContain('FITTING');
		expect(JSON.stringify(h.bodies[1]).split('FITTING')).toHaveLength(2);
		expect(conversationsStore.activeConversation?.id).toBe('conv-1');
	});

	it('pending budget: a new chat cannot compact an oversized first input', async () => {
		const h = setupFullChat(() => sse(SUMMARY));
		conversationsStore.activeMessages = [];
		const large = 'UNSENT'.repeat(10000);
		expect(chatStore.sendGate('c1', large)).toBe('blocked');
		conversationsStore.activeConversation = null;
		expect(chatStore.sendGate(undefined, 'short')).toBe('send');
		const refused = await chatStore.sendMessage(large);
		expect(refused?.unsent).toBe(true);
		expect(draftMessagesStore.getDraftMessage(undefined).message).toBe(large);
		expect(h.bodies).toHaveLength(0);
		draftMessagesStore.clearDraftMessage(undefined);
	});

	it('pending budget: queued files and direct extras survive refusal', async () => {
		const h = setupFullChat(() => sse(SUMMARY));
		const files = [{ name: 'upload.txt' }] as ChatUploadedFile[];
		const extras = [{ content: 'UNSENT'.repeat(10000) } as never];
		chatStore.setChatLoading('c1', true);
		await chatStore.sendMessage('attached', extras, files);
		chatStore.setChatLoading('c1', false);
		const queued = chatStore.consumePendingMessage('c1')!;
		expect(queued.files).toEqual(files);
		const refused = await chatStore.sendMessage(queued.content, queued.extras, queued.files);
		expect(refused?.extras).toBe(extras);
		expect(draftMessagesStore.getDraftMessage('conv-1').files).toEqual(files);
		expect(h.bodies).toHaveLength(1);
		draftMessagesStore.clearDraftMessage('conv-1');
	});

	it('#1: a failed auto-compaction after switching to B sends nothing into B; A keeps the draft', async () => {
		const h = setupFullChat(() => {
			conversationsStore.activeConversation = {
				currNode: null,
				id: 'b',
				lastModified: 0,
				name: 'B'
			};
			conversationsStore.activeMessages = [];

			return sse('Let me check.', { finish: 'tool_calls', toolCall: true });
		});
		const created = vi.mocked(DatabaseService.createMessageBranch);

		expect(chatStore.sendGate('c1', 'my question')).toBe('compact');
		await chatStore.sendMessage('my question');

		expect(h.bodies).toHaveLength(1);
		expect(created).not.toHaveBeenCalled();
		expect(draftMessagesStore.getDraftMessage('c1').message).toBe('my question');
		expect(draftMessagesStore.getDraftMessage('b').message).toBe('');
		draftMessagesStore.clearDraftMessage('c1');
	});

	it('#2: ownership is taken synchronously: a second compaction cannot slip in', async () => {
		let release: () => void = () => {};

		const gate = new Promise<void>((r) => (release = r));

		setupFullChat(() => sse(''));
		vi.stubGlobal(
			'fetch',
			vi.fn(async () => {
				await gate;

				return new Response('data: [DONE]\n\n', {
					headers: { 'Content-Type': 'text/event-stream' }
				});
			})
		);

		const first = chatStore.compactConversation('c1');

		expect(chatStore.compaction).toMatchObject({ convId: 'c1' });
		expect(chatStore.isChatLoadingInternal('c1')).toBe(true);
		expect(await chatStore.compactConversation('c1')).toEqual({
			error: 'A compaction is already running'
		});
		release();
		expect(await first).toMatchObject({ error: expect.any(String) });
		expect(chatStore.compaction).toBeNull();
		expect(chatStore.isChatLoadingInternal('c1')).toBe(false);
	});

	it('#5: auto-compaction off + no room above the reserve = the send is refused', () => {
		setupFullChat(() => sse(''));
		settingsStore.config = { ...settingsStore.config, autoCompact: false };
		expect(chatStore.sendGate('c1', 'more')).toBe('blocked');
		settingsStore.config = { ...settingsStore.config, autoCompact: true };
		expect(chatStore.sendGate('c1', 'more')).toBe('compact');
	});

	it('#3: request ceilings apply after the custom JSON over every alias', async () => {
		const body: Record<string, unknown> = {
			max_completion_tokens: 900,
			max_tokens: -1,
			n_predict: 5000,
			reasoning_budget_tokens: 8192
		};

		applyRequestCeilings(body, { maxTokens: 1000, thinkingBudget: 250 });
		expect(body).toEqual({
			max_tokens: 900,
			reasoning_budget_tokens: 250,
			thinking_budget_tokens: 250
		});

		const bodies: Record<string, unknown>[] = [];

		vi.stubGlobal(
			'fetch',
			vi.fn(async (_u: string, init?: RequestInit) => {
				bodies.push(JSON.parse(String(init?.body)));

				return new Response('{}', { status: 500 });
			})
		);
		await ChatService.sendMessage([{ content: 'x', role: 'user' }], {
			custom: '{"max_tokens":-1,"thinking_budget_tokens":8192,"logit_bias":{"7":1}}',
			logitBias: { '9': -2 },
			maxTokensCeiling: 300,
			stream: false,
			thinkingBudgetCap: 150
		} as never).catch(() => {});

		expect(bodies[0]).toMatchObject({
			logit_bias: { '7': 1, '9': -2 },
			max_tokens: 300,
			thinking_budget_tokens: 150
		});
	});

	it('#4: summary validation', () => {
		const ok = { completed: true, finishReason: 'stop', text: SUMMARY };

		expect(summaryRejection(ok)).toBeNull();
		expect(summaryRejection({ ...ok, completed: false })).toMatch(/before completion/);
		expect(summaryRejection({ ...ok, toolCalls: '[{"id":"1"}]' })).toMatch(/tool call/);
		expect(summaryRejection({ ...ok, finishReason: 'length' })).toMatch(/length limit/);
		expect(summaryRejection({ ...ok, finishReason: undefined })).toMatch(/did not finish/);
		expect(summaryRejection({ ...ok, text: 'short' })).toMatch(/too short/);
	});

	it('#7: thinking of a capped reply is at most half the cap; none for a tiny cap', () => {
		expect(cappedThinkingBudget(undefined)).toBeUndefined();
		expect(cappedThinkingBudget(256)).toBe(128);
		expect(cappedThinkingBudget(255)).toBe(0);
		expect(cappedThinkingBudget(10001)).toBe(5000);
	});

	it('#8: tool results are estimated at 2.5 chars/token, every estimate +10 %', () => {
		const text = 'z'.repeat(250);

		expect(estimateMessageTokens(msg(MessageRole.TOOL, text))).toBe(Math.ceil((100 + 8) * 1.1));
		expect(estimateMessageTokens(msg(MessageRole.USER, text))).toBe(Math.ceil((84 + 8) * 1.1));
	});
});

describe('W1: later turns of an agentic flow', () => {
	afterEach(cleanup);

	it('cap at free - derived reserve after the tool results; 0 = stop the flow', () => {
		vi.spyOn(modelsStore.props, 'getModelContextSize').mockReturnValue(20000);
		setConfig();

		const cap = (
			agenticStore as unknown as {
				laterTurnMaxTokens: (t: object, m: object[], model: string) => number | undefined;
			}
		).laterTurnMaxTokens.bind(agenticStore);
		const turn = [
			{ content: 'q', role: 'user' },
			{ content: '', role: 'assistant', tool_calls: [] },
			{ content: 'x'.repeat(300), role: 'tool', tool_call_id: '1' }
		];
		// tool result at 2.5 chars/token + 10 %: ceil((120 + 8) * 1.1) = 141
		const used = 5000 + 141;
		const { reserve } = contextBudget({
			nCtx: 20000,
			summaryPrompt: CONTEXT_RESERVE.DEFAULT_SUMMARY_PROMPT,
			summaryTokens: 1000,
			used
		});

		expect(cap(t(100, 4800, 100), turn, 'm')).toBe(20000 - used - reserve);
		expect(cap(t(100, 17000, 100), turn, 'm')).toBe(0);
	});
});

// ── astra verification of W1.2 ─────────────────────────────────────────────────────────────────

describe('W1.2 fixes (astra verification)', () => {
	afterEach(cleanup);

	const N_CTX = 20000;
	const conv = { currNode: 'a2', id: 'c1', lastModified: 0, name: 'Plan' } as DatabaseConversation;
	const PARTIAL = 'Step 1 is done. Now the long part of the answer continues here and';

	function rows(last = 'answer two', timings = t(20, 1000, 9000)): DatabaseMessage[] {
		return [
			{ ...msg(MessageRole.SYSTEM, 'be brief'), id: 'sys', parent: 'root' },
			{ ...msg(MessageRole.USER, 'question one'), id: 'u1', parent: 'sys' },
			{
				...msg(MessageRole.ASSISTANT, 'answer one', { timings: t(30, 0, 970) }),
				id: 'a1',
				parent: 'u1'
			},
			{ ...msg(MessageRole.USER, 'question two'), id: 'u2', parent: 'a1' },
			{ ...msg(MessageRole.ASSISTANT, last, { timings }), id: 'a2', parent: 'u2' }
		];
	}

	const B = { currNode: null, id: 'b', lastModified: 0, name: 'B' } as DatabaseConversation;

	it('#1: a compaction finishing after the user moved to B links the continuation, B stays open', async () => {
		setConfig();
		harness(N_CTX, rows(), conv, () => {
			conversationsStore.activeConversation = structuredClone(B);
			conversationsStore.activeMessages = [];

			return sse(SUMMARY);
		});

		const { goto } = await import('$app/navigation');

		vi.mocked(goto).mockClear();

		const result = await chatStore.compactConversation('c1');

		expect(result).toMatchObject({ convId: 'conv-1' });
		expect(conversationsStore.activeConversation?.id).toBe('b');
		expect(goto).not.toHaveBeenCalled();
		expect(conversationsStore.loadConversation).not.toHaveBeenCalled();
	});

	it("#2: A's queued message is never sent into B (plain reply drain)", async () => {
		setConfig({ customJson: '' });

		const h = harness(N_CTX, rows(), conv, () => {
			conversationsStore.activeConversation = structuredClone(B);
			conversationsStore.activeMessages = [];

			return sse('reply');
		});
		const rs = rows();
		const userNew = { ...msg(MessageRole.USER, 'q3'), id: 'u3', parent: 'a2' };
		const assistantNew = { ...msg(MessageRole.ASSISTANT, ''), id: 'a3', parent: 'u3' };

		chatStore.injectPendingMessage('c1', 'queued in A');
		await chatStore.streamChatCompletion([...rs, userNew], assistantNew);

		for (let i = 0; i < 50 && !draftMessagesStore.getDraftMessage('c1').message; i++) {
			await new Promise((r) => setTimeout(r, 5));
		}

		expect(h.bodies).toHaveLength(1);
		expect(draftMessagesStore.getDraftMessage('c1').message).toBe('queued in A');
		expect(draftMessagesStore.getDraftMessage('b').message).toBe('');
		draftMessagesStore.clearDraftMessage('c1');
	});

	it("#2: A's steering message after an agentic flow is never sent into B", async () => {
		setConfig({ customJson: '' });

		const h = harness(N_CTX, rows(), conv, () => sse('x'));

		vi.mocked(agenticStore.runAgenticFlow).mockImplementation(async () => {
			conversationsStore.activeConversation = structuredClone(B);
			conversationsStore.activeMessages = [];

			return { handled: true };
		});
		vi.spyOn(agenticStore, 'consumePendingSteeringMessage').mockReturnValue({
			content: 'steer A'
		} as never);

		const assistantNew = { ...msg(MessageRole.ASSISTANT, ''), id: 'a3', parent: 'a2' };

		await chatStore.streamChatCompletion(rows(), assistantNew);

		expect(h.bodies).toHaveLength(0);
		expect(draftMessagesStore.getDraftMessage('c1').message).toBe('steer A');
		draftMessagesStore.clearDraftMessage('c1');
	});

	it('#3: input queued during a mid-turn compaction is sent once, in the new chat, after the continuation', async () => {
		setConfig({ customJson: '' });

		const h = harness(N_CTX, rows(PARTIAL, t(20, 1000, 15000)), conv, (b, n) => {
			if (n === 1) return sse(SUMMARY);

			if (b.continue_final_message) return sse(' finishes.', { timings: t(5, 600, 9) });

			return sse('follow-up answer');
		});

		chatStore.injectPendingMessage('c1', 'follow-up');
		await chatStore.afterReply('c1', 'a2', { byReserve: true, finish: 'length', toolCalls: false });

		for (let i = 0; i < 100 && h.bodies.length < 3; i++) await new Promise((r) => setTimeout(r, 5));

		expect(h.bodies).toHaveLength(3);
		expect(h.bodies[1].continue_final_message).toBe(true);

		const third = h.bodies[2].messages as Record<string, unknown>[];

		expect(third.at(-1)).toMatchObject({ content: 'follow-up', role: 'user' });
		// the continued reply precedes it, in the new chat
		expect(third.at(-2)).toMatchObject({ content: PARTIAL + ' finishes.', role: 'assistant' });
		expect(chatStore.consumePendingMessage('c1')).toBeNull();
		expect(chatStore.consumePendingMessage('conv-1')).toBeNull();
	}, 60000);

	it('#4: excluded reasoning stays on the prefill being continued, not on earlier messages', async () => {
		const bodies: Record<string, unknown>[] = [];

		vi.stubGlobal(
			'fetch',
			vi.fn(async (_u: string, init?: RequestInit) => {
				bodies.push(JSON.parse(String(init?.body)));

				return new Response('{}', { status: 500 });
			})
		);
		await ChatService.sendMessage(
			[
				{ content: 'q', role: 'user' },
				{ content: 'a', reasoning_content: 'old thought', role: 'assistant' },
				{ content: 'q2', role: 'user' },
				{ content: '', reasoning_content: 'thinking so far', role: 'assistant' }
			],
			{ continueFinalMessage: true, excludeReasoningFromContext: true, stream: false } as never
		).catch(() => {});

		const m = bodies[0].messages as Record<string, unknown>[];

		expect(m[1].reasoning_content).toBeUndefined();
		expect(m[3]).toMatchObject({ reasoning_content: 'thinking so far', role: 'assistant' });
	});

	it('#5: custom JSON cannot replace the continuation messages or flags', async () => {
		const bodies: Record<string, unknown>[] = [];

		vi.stubGlobal(
			'fetch',
			vi.fn(async (_u: string, init?: RequestInit) => {
				bodies.push(JSON.parse(String(init?.body)));

				return new Response('{}', { status: 500 });
			})
		);
		await ChatService.sendMessage(
			[
				{ content: 'q', role: 'user' },
				{ content: 'partial', role: 'assistant' }
			],
			{
				continueFinalMessage: true,
				custom:
					'{"continue_final_message":false,"add_generation_prompt":true,"messages":[{"role":"user","content":"x"}]}',
				stream: false
			} as never
		).catch(() => {});

		expect(bodies[0]).toMatchObject({ add_generation_prompt: false, continue_final_message: true });
		expect((bodies[0].messages as Record<string, unknown>[]).at(-1)).toMatchObject({
			content: 'partial',
			role: 'assistant'
		});
	});

	it('#6: with no measurement yet, the tool definitions count; a measured prompt already has them', () => {
		setConfig();
		vi.spyOn(agenticStore, 'getConfig').mockReturnValue({ enabled: true } as never);

		const tools = [{ function: { description: 'd'.repeat(5000), name: 'big' }, type: 'function' }];

		conversationsStore.activeConversation = {
			...conv,
			toolsSnapshot: JSON.stringify(tools)
		} as DatabaseConversation;

		const fresh = [msg(MessageRole.USER, 'hi')];
		const measured = rows();
		const toolsTokens = Math.ceil(Math.ceil(JSON.stringify(tools).length / 2.5) * 1.1);

		expect(chatStore.usedTokens(fresh, 20000, 'c1')).toBe(
			estimateMessageTokens(fresh[0]) + toolsTokens
		);
		expect(chatStore.usedTokens(measured, 20000, 'c1')).toBe(10020);
	});
});

describe('W1.2 round 2 (astra re-verification)', () => {
	afterEach(cleanup);

	const N_CTX = 20000;
	const conv = { currNode: 'a2', id: 'c1', lastModified: 0, name: 'Plan' } as DatabaseConversation;

	function rows(last: string, timings: ReturnType<typeof t>): DatabaseMessage[] {
		return [
			{ ...msg(MessageRole.SYSTEM, 'be brief'), id: 'sys', parent: 'root' },
			{ ...msg(MessageRole.USER, 'question one'), id: 'u1', parent: 'sys' },
			{
				...msg(MessageRole.ASSISTANT, 'answer one', { timings: t(30, 0, 970) }),
				id: 'a1',
				parent: 'u1'
			},
			{ ...msg(MessageRole.USER, 'question two'), id: 'u2', parent: 'a1' },
			{ ...msg(MessageRole.ASSISTANT, last, { timings }), id: 'a2', parent: 'u2' }
		];
	}

	it('#1: a switch to B during the awaited read of the continuation keeps B open (no navigation)', async () => {
		setConfig();

		const h = harness(N_CTX, rows('answer two', t(20, 1000, 9000)), conv, () => sse(SUMMARY));
		const read = vi.mocked(DatabaseService.getConversationMessages).getMockImplementation()!;

		vi.mocked(DatabaseService.getConversationMessages).mockImplementation(async (id) => {
			if (id !== 'c1') {
				// the user opens B while the continuation is being read
				conversationsStore.activeConversation = {
					currNode: null,
					id: 'b',
					lastModified: 0,
					name: 'B'
				};
				conversationsStore.activeMessages = [];
			}

			return read(id);
		});

		const { goto } = await import('$app/navigation');

		vi.mocked(goto).mockClear();

		expect(await chatStore.compactConversation('c1')).toMatchObject({ convId: 'conv-1' });
		expect(conversationsStore.activeConversation?.id).toBe('b');
		expect(goto).not.toHaveBeenCalled();
		expect(h.convs.get('c1')).toMatchObject({ compactedIntoConversationId: 'conv-1' });
	});

	it('#2: a continuation is joined verbatim - repeated rows and code survive', async () => {
		setConfig();

		const PART = '| row | 1 |\n| row | 1 |\n| row | 1 |\nconst a = 1;\nconst a = 1;\n';
		// the continuation legitimately starts with the same rows / lines again (>= 24 chars)
		const MORE = '| row | 1 |\n| row | 1 |\nconst a = 1;\nconst a = 1;\nend';
		const h = harness(N_CTX, rows(PART, t(20, 1000, 15000)), conv, (_b, n) =>
			n === 1 ? sse(SUMMARY) : sse(MORE, { timings: t(5, 600, 9) })
		);

		expect(joinWithOverlap(PART, MORE).overlap).toBeGreaterThanOrEqual(24);

		await chatStore.afterReply('c1', 'a2', { byReserve: true, finish: 'length', toolCalls: false });

		expect(h.pathOf('conv-1').at(-1)!.content).toBe(PART + MORE);
	}, 60000);
});

describe('v54 live smoke F4: the server echoes the prefill before the continuation', () => {
	afterEach(cleanup);

	function echoStream(parts: { reasoning?: string; content?: string }[]): Response {
		const chunks = parts.map(
			(p) =>
				`data: ${JSON.stringify({
					choices: [
						{
							delta: {
								...(p.reasoning ? { reasoning_content: p.reasoning } : {}),
								...(p.content ? { content: p.content } : {})
							}
						}
					]
				})}\n\n`
		);

		chunks.push(
			`data: ${JSON.stringify({ choices: [{ delta: {}, finish_reason: 'stop' }], timings: t(5, 600, 9) })}\n\n`
		);
		chunks.push('data: [DONE]\n\n');

		return new Response(chunks.join(''), { headers: { 'Content-Type': 'text/event-stream' } });
	}

	it('joinContinuation drops an exact echo of the partial; no or partial echo = joined as is', () => {
		expect(joinContinuation('abc', 'abcdef')).toBe('abcdef');
		expect(joinContinuation('abc', 'def')).toBe('abcdef');
		expect(joinContinuation('abc', 'ab')).toBe('abcab');
		expect(joinContinuation('', 'x')).toBe('x');
		// while the echo streams, the partial alone is shown
		expect(liveContinuation('abcdef', 'abc')).toBe('abcdef');
		expect(liveContinuation('abc', 'abcde')).toBe('abcde');
	});

	it('rule 2: reasoning and content echoed, then new text -> each appears once', async () => {
		setConfig();

		const THINK = 'I need to list all the steps carefully. ';
		const PART = 'Step 1 is done. Now the long part continues and';
		const h = harness(
			20000,
			[
				{ ...msg(MessageRole.SYSTEM, 'be brief'), id: 'sys', parent: 'root' },
				{ ...msg(MessageRole.USER, 'question one'), id: 'u1', parent: 'sys' },
				{
					...msg(MessageRole.ASSISTANT, 'answer one', { timings: t(30, 0, 970) }),
					id: 'a1',
					parent: 'u1'
				},
				{ ...msg(MessageRole.USER, 'write it all'), id: 'u2', parent: 'a1' },
				{
					...msg(MessageRole.ASSISTANT, PART, {
						reasoningContent: THINK,
						timings: t(20, 1000, 15000)
					}),
					id: 'a2',
					parent: 'u2'
				}
			],
			{ currNode: 'a2', id: 'c1', lastModified: 0, name: 'L' } as DatabaseConversation,
			(_b, n) =>
				n === 1
					? sse(SUMMARY)
					: echoStream([
							{ reasoning: THINK.slice(0, 10) },
							{ reasoning: THINK.slice(10) },
							{ content: PART.slice(0, 20) },
							{ content: PART.slice(20) },
							{ content: ' finishes.' }
						])
		);

		await chatStore.afterReply('c1', 'a2', { byReserve: true, finish: 'length', toolCalls: false });

		const last = h.pathOf('conv-1').at(-1)!;

		expect(last.content).toBe(PART + ' finishes.');
		expect(last.reasoningContent).toBe(THINK);
	}, 60000);

	it('rule 3 guard: the echoed reply is not repeated', async () => {
		setConfig();

		const REPLY = 'Here are the three primary colors:';
		const h = harness(
			100000,
			[
				{ ...msg(MessageRole.USER, 'colors?'), id: 'u1', parent: 'root' },
				{
					...msg(MessageRole.ASSISTANT, REPLY, { timings: t(10, 100, 12) }),
					id: 'a1',
					parent: 'u1'
				}
			],
			{ currNode: 'a1', id: 'c1', lastModified: 0, name: 'G' } as DatabaseConversation,
			(_b, _n, url) =>
				url.includes('tokenize')
					? new Response(JSON.stringify({ tokens: [248046] }))
					: echoStream([{ content: REPLY }, { content: '\n\n1. red\n2. green\n3. blue' }])
		);

		await chatStore.afterReply('c1', 'a1', { byReserve: true, finish: 'stop', toolCalls: false });

		expect(h.db.get('a1')!.content).toBe(REPLY + '\n\n1. red\n2. green\n3. blue');
	}, 60000);
});

describe('astra v55: whitespace-normalised echo detection', () => {
	afterEach(cleanup);

	it('exact echo: dropped', () => {
		expect(joinContinuationChecked('Hello world', 'Hello world!')).toEqual({
			mismatch: false,
			text: 'Hello world!'
		});
	});

	it('template whitespace normalisation: still an echo, the partial text kept', () => {
		expect(joinContinuationChecked('Hello  world', 'Hello world!')).toEqual({
			mismatch: false,
			text: 'Hello  world!'
		});
		expect(
			joinContinuationChecked('line one\n\n  line two  ', 'line one\nline two and more')
		).toEqual({ mismatch: false, text: 'line one\n\n  line two and more' });
	});

	it('an echo that diverges inside the prefill region: joined verbatim and reported', () => {
		const partial = 'The quick brown fox jumps over the lazy dog';
		const r = joinContinuationChecked(partial, 'The quick brown fox leaps over the lazy cat. Then');

		expect(r.mismatch).toBe(true);
		expect(r.text).toBe(partial + 'The quick brown fox leaps over the lazy cat. Then');
	});

	it('no echo: joined as is, not reported', () => {
		expect(joinContinuationChecked('Step 1 done and', ' step 2 follows.')).toEqual({
			mismatch: false,
			text: 'Step 1 done and step 2 follows.'
		});
		expect(joinContinuationChecked('', 'x')).toEqual({ mismatch: false, text: 'x' });
	});

	it('a diverging echo marks the continued message (echoMismatch) and joins verbatim', async () => {
		setConfig();

		const REPLY = 'Here are the three primary colors of light:';
		const h = harness(
			100000,
			[
				{ ...msg(MessageRole.USER, 'colors?'), id: 'u1', parent: 'root' },
				{
					...msg(MessageRole.ASSISTANT, REPLY, { timings: t(10, 100, 12) }),
					id: 'a1',
					parent: 'u1'
				}
			],
			{ currNode: 'a1', id: 'c1', lastModified: 0, name: 'G' } as DatabaseConversation,
			(_b, _n, url) =>
				url.includes('tokenize')
					? new Response(JSON.stringify({ tokens: [248046] }))
					: sse('Here are the three primary colours of paint: red, yellow, blue.')
		);
		const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});

		await chatStore.afterReply('c1', 'a1', { byReserve: true, finish: 'stop', toolCalls: false });

		expect(h.db.get('a1')!.echoMismatch).toBe(true);
		expect(h.db.get('a1')!.content).toBe(
			REPLY + 'Here are the three primary colours of paint: red, yellow, blue.'
		);
		expect(warn).toHaveBeenCalled();
	}, 60000);
});

describe('agentic stream failure and recovery', () => {
	afterEach(() => {
		chatStore.showErrorDialog(null);
		cleanup();
	});
	const failure = {
		code: 503,
		type: 'unavailable_error',
		message: 'Compute device lost. Server restart required.',
		reason: 'device_lost',
		retryable: false
	};
	const packet = (event: unknown) => 'data: ' + JSON.stringify(event) + '\n\n';

	it.each(['', 'partial', 'no timings', 'stop', 'switch'])(
		'never copies a previous step over "%s" after 16 tools',
		async (scenario) => {
			const stopped = scenario === 'stop';
			const switched = scenario === 'switch';
			const partial = switched || scenario === 'partial' ? 'partial' : '';
			const beforeHeaders = scenario === 'no timings';
			const user = msg(MessageRole.USER, 'synthetic', { parent: 'root' });
			const first = msg(MessageRole.ASSISTANT, '', { parent: user.id });
			const conv = {
				id: 'c1',
				currNode: first.id,
				name: 'synthetic',
				lastModified: 1,
				toolsSnapshot: JSON.stringify([{ type: 'function', function: { name: 'fixture' } }])
			};
			const cancel = vi.spyOn(ChatService, 'cancelServerStream').mockResolvedValue();
			const { db, bodies, pathOf } = harness(50000, [user, first], conv, async (_body, i) => {
				if (i > 17) throw Error('unexpected replay');
				if (i <= 16) {
					const call = {
						function: { arguments: '{}', name: 'fixture' },
						id: 'tc-' + i,
						index: 0,
						type: 'function'
					};
					return new Response(
						packet({ choices: [{ delta: { content: 'step ' + i } }] }) +
							packet({ choices: [{ delta: { tool_calls: [call] } }] }) +
							packet({
								choices: [{ delta: {}, finish_reason: 'tool_calls' }],
								timings: t(100, i * 1000, 60)
							}) +
							'data: [DONE]\n\n'
					);
				}
				if (beforeHeaders) return Response.json({ error: failure }, { status: 503 });

				if (stopped) {
					await chatStore.stopGenerationForChat(conv.id);
					throw new DOMException('Stopped', 'AbortError');
				}

				if (switched) {
					const foreign = msg(MessageRole.ASSISTANT, 'other chat', { convId: 'foreign' });

					conversationsStore.activeConversation = { ...conv, id: 'foreign', currNode: foreign.id };
					conversationsStore.activeMessages = [foreign];
					chatStore.setChatStreaming('foreign', foreign.content, foreign.id);
				}

				return new Response(
					packet({ choices: [{ delta: { role: 'assistant' } }], timings: t(0, 17111, 0) }) +
						(partial ? packet({ choices: [{ delta: { content: partial } }] }) : '') +
						packet({ error: failure })
				);
			});
			setConfig({ preEncodeConversation: true });
			vi.mocked(agenticStore.runAgenticFlow).mockRestore();
			vi.mocked(agenticStore.getConfig).mockReturnValue({
				enabled: true,
				maxTurns: beforeHeaders ? 16 : 20
			} as never);
			const extend = vi.spyOn(AgenticGates.prototype, 'requestContinue').mockResolvedValue(true);
			vi.spyOn(serverStore, 'isRouterMode', 'get').mockReturnValue(false);
			vi.spyOn(serverStore, 'contextSize', 'get').mockReturnValue(50000);
			vi.mocked(modelsStore.props.getModelContextSize).mockReturnValue(null);
			vi.spyOn(toolsStore, 'fetchServerTools').mockResolvedValue();
			vi.spyOn(toolsStore, 'getToolSource').mockReturnValue(ToolSource.SERVER);
			vi.spyOn(toolsStore, 'getToolServerLabel').mockReturnValue('fixture');
			vi.spyOn(toolsStore, 'getPermissionKey').mockReturnValue('server:fixture');
			vi.spyOn(permissionsStore, 'hasTool').mockReturnValue(true);
			vi.spyOn(conversationsStore.preferences, 'policyEnabledServerIds').mockReturnValue([]);
			const execute = vi
				.spyOn(ToolsService, 'executeTool')
				.mockResolvedValue({ content: 'result', isError: false });
			const resume = vi.spyOn(ChatService, 'resumeStream').mockResolvedValue(null);
			const warm = vi.spyOn(ChatService, 'areAllSlotsIdle').mockResolvedValue(false);
			const complete = vi.fn();
			const onError = vi.fn();
			await chatStore.streamChatCompletion([user], first, complete, onError);

			const last = pathOf(conv.id).at(-1)!;
			expect(db.get(last.id)?.content).toBe(partial);
			expect(last.timings?.cache_n).toBe(beforeHeaders || stopped ? undefined : 17111);
			expect(extend).toHaveBeenCalledTimes(beforeHeaders ? 1 : 0);
			expect(cancel).toHaveBeenCalledTimes(stopped ? 1 : 0);
			expect(last.toolCalls).toBe('');
			expect(pathOf(conv.id).at(-3)?.content).toBe('step 16');
			expect(execute).toHaveBeenCalledTimes(16);
			expect(bodies).toHaveLength(17);
			const used = 16160 + estimateApiMessageTokens({ content: 'result', role: MessageRole.TOOL });
			const cfg = conversationsStore.getContextConfig(conv.id);
			const { reserve } = contextBudget({ ...cfg, nCtx: 50000, used });
			expect(bodies[16].max_tokens).toBe(50000 - used - reserve);
			expect(bodies[16].max_tokens as number).toBeLessThan(bodies[0].max_tokens as number);
			expect(resume).not.toHaveBeenCalled();
			expect(warm).not.toHaveBeenCalled();
			expect(complete).not.toHaveBeenCalled();
			if (stopped) {
				expect(onError).not.toHaveBeenCalled();
			} else {
				expect(onError).toHaveBeenCalledExactlyOnceWith(
					expect.objectContaining(failureFields(failure))
				);
			}
			if (switched) {
				const foreign = conversationsStore.activeMessages[0];

				expect(foreign.content).toBe('other chat');
				expect(conversationsStore.activeConversation?.currNode).toBe(foreign.id);
				expect(chatStore.chatStreamingStates.get('foreign')?.response).toBe('other chat');
				expect(chatStore.currentResponse).toBe('other chat');
				chatStore.clearChatStreaming('foreign');
			}
			expect(chatStore.chatStreamingStates.has(conv.id)).toBe(false);
			expect(ChatService.getStreamState(conv.id)).toBeNull();
		}
	);

	function failureFields(e: typeof failure) {
		return { message: e.message, reason: e.reason, retryable: e.retryable };
	}

	it('treats a structured error before DONE as terminal, even alongside a tool delta', async () => {
		const complete = vi.fn(),
			error = vi.fn();
		const call = {
			function: { arguments: '{}', name: 'fixture' },
			id: 'tc',
			index: 0,
			type: 'function'
		};
		const response = new Response(
			packet({ choices: [{ delta: { tool_calls: [call] } }] }) +
				packet({ error: failure }) +
				'data: [DONE]\n\n'
		);
		await expect(
			ChatService.handleStreamResponse(response, undefined, complete, error)
		).rejects.toMatchObject(failureFields(failure));
		expect(complete).not.toHaveBeenCalled();
		expect(error).toHaveBeenCalledTimes(1);
	});

	it('preserves the server reason on a plain 503 and reports it once', async () => {
		const detail = { ...failure, reason: 'memory_unavailable', retryable: true };
		const error = vi.fn();
		const fetch = vi.fn(async () => Response.json({ error: detail }, { status: 503 }));
		vi.stubGlobal('fetch', fetch);
		await expect(
			ChatService.sendMessage(
				[{ content: 'x', role: 'user' }],
				{ stream: true, onError: error } as never,
				'c1'
			)
		).rejects.toMatchObject(failureFields(detail));
		expect(error).toHaveBeenCalledTimes(1);
		expect(fetch).toHaveBeenCalledTimes(1);
		expect(ChatService.getStreamState('c1')).toBeNull();
	});

	it('resumes transport EOF from a complete SSE line exactly once', async () => {
		const delta = (content: string) => packet({ choices: [{ delta: { content } }] });
		const one = delta('one');
		const complete = vi.fn();
		const resume = vi.spyOn(ChatService, 'resumeStream').mockImplementation(async () => {
			expect(ChatService.getStreamState('c1')?.bytesReceived).toBe(
				new TextEncoder().encode(one).length
			);
			return new Response(delta('two') + 'data: [DONE]\n\n');
		});
		await ChatService.handleStreamResponse(
			new Response(one + 'data: {"'),
			undefined,
			complete,
			undefined,
			undefined,
			undefined,
			undefined,
			undefined,
			undefined,
			'c1'
		);
		expect(complete.mock.calls[0][0]).toBe('onetwo');
		expect(complete).toHaveBeenCalledTimes(1);
		expect(resume).toHaveBeenCalledTimes(1);
		expect(ChatService.getStreamState('c1')).toBeNull();
	});

	it('surfaces an error received on the resumed connection without another resume', async () => {
		const error = vi.fn(),
			complete = vi.fn();
		const resume = vi
			.spyOn(ChatService, 'resumeStream')
			.mockResolvedValue(new Response(packet({ error: failure })));
		await expect(
			ChatService.handleStreamResponse(
				new Response(packet({})),
				undefined,
				complete,
				error,
				undefined,
				undefined,
				undefined,
				undefined,
				undefined,
				'c1'
			)
		).rejects.toMatchObject(failureFields(failure));
		expect(error).toHaveBeenCalledTimes(1);
		expect(resume).toHaveBeenCalledTimes(1);
		expect(complete).not.toHaveBeenCalled();
		expect(ChatService.getStreamState('c1')).toBeNull();
	});

	it('ignores a stale partial on a different assistant branch', async () => {
		const leaf = msg(MessageRole.ASSISTANT, 'selected', { parent: 'root' });
		const conv = { id: 'c1', currNode: leaf.id, name: 'synthetic', lastModified: 1 };
		const { db } = harness(50000, [leaf], conv, () => {
			throw Error('unexpected request');
		});
		chatStore.setChatStreaming(conv.id, 'stale', 'other');
		await (
			chatStore as unknown as { savePartialResponseIfNeeded: (id: string) => Promise<void> }
		).savePartialResponseIfNeeded(conv.id);
		expect(db.get(leaf.id)?.content).toBe('selected');
		expect(DatabaseService.updateMessage).not.toHaveBeenCalled();
	});

	it('keeps router fallback separate and respects an explicit reply limit', () => {
		setConfig({ max_tokens: 4096 });
		vi.spyOn(modelsStore.props, 'getModelContextSize').mockReturnValue(null);
		vi.spyOn(serverStore, 'contextSize', 'get').mockReturnValue(20000);
		const router = vi.spyOn(serverStore, 'isRouterMode', 'get').mockReturnValue(false);
		const cap = (
			agenticStore as unknown as {
				laterTurnMaxTokens: (t: object, m: object[], model: string) => number | undefined;
			}
		).laterTurnMaxTokens.bind(agenticStore);
		expect(cap(t(1, 1000, 1), [], '')).toBe(4096);
		expect(cap(t(1, 18000, 1), [], '')).toBe(0);
		router.mockReturnValue(true);
		expect(cap(t(1, 18000, 1), [], 'pending')).toBe(4096);
	});
});
