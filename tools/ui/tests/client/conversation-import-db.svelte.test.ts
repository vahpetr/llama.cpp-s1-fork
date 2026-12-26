import { MessageRole, MessageType } from '$lib/enums';
import { DatabaseService } from '$lib/services/database.service';
import type { ExportedConversation } from '$lib/types/database';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ConversationTransferService } from '$lib/services/conversation-transfer.service';
import { conversationsStore } from '$lib/stores/conversations/index.svelte';

function makeSession(id: string): ExportedConversation {
	return {
		conv: { currNode: `${id}-msg`, id, lastModified: 0, name: `Chat ${id}` },
		messages: [
			{
				children: [],
				content: `hello from ${id}`,
				convId: id,
				id: `${id}-msg`,
				parent: null,
				role: MessageRole.USER,
				timestamp: 0,
				type: MessageType.TEXT
			}
		]
	} as unknown as ExportedConversation;
}

afterEach(async () => {
	vi.restoreAllMocks();
	conversationsStore.activeConversation = null;
	const conversations = await DatabaseService.getAllConversations();

	await DatabaseService.bulkDeleteConversations(conversations.map((conv) => conv.id));
});

/**
 * An import leaves a conversation already in the database untouched, so the
 * caller needs to know what was written to report it instead of echoing the
 * selection back at the user.
 */
describe('DatabaseService.importConversations', () => {
	it('reports the conversations it wrote', async () => {
		const { imported, skipped } = await DatabaseService.importConversations([
			makeSession('a'),
			makeSession('b')
		]);

		expect(imported.map((conv) => conv.id)).toEqual(['a', 'b']);
		expect(skipped).toEqual([]);
		expect(await DatabaseService.getConversationMessages('a')).toHaveLength(1);
	});

	it('reports an existing conversation as skipped and leaves it untouched', async () => {
		await DatabaseService.importConversations([makeSession('a')]);
		await DatabaseService.updateConversation('a', { name: 'Renamed locally' });

		const { imported, skipped } = await DatabaseService.importConversations([makeSession('a')]);

		expect(imported).toEqual([]);
		expect(skipped.map((conv) => conv.id)).toEqual(['a']);
		expect((await DatabaseService.getConversation('a'))?.name).toBe('Renamed locally');
	});

	it('imports the new conversations of a partially known selection', async () => {
		await DatabaseService.importConversations([makeSession('a')]);

		const { imported, skipped } = await DatabaseService.importConversations([
			makeSession('a'),
			makeSession('b')
		]);

		expect(imported.map((conv) => conv.id)).toEqual(['b']);
		expect(skipped.map((conv) => conv.id)).toEqual(['a']);
	});
});

describe('conversation recovery', () => {
	it('rolls back a selection with a reused message id, leaving the original untouched', async () => {
		const original = makeSession('a');
		await DatabaseService.importConversations([original]);
		const clone = makeSession('clone');
		clone.messages[0].id = original.messages[0].id;
		clone.conv.currNode = clone.messages[0].id;

		await expect(DatabaseService.importConversations([makeSession('b'), clone])).rejects.toThrow();
		expect(await DatabaseService.getAllConversations()).toEqual([original.conv]);
		expect(await DatabaseService.getConversationMessages('a')).toEqual(original.messages);
		expect(await DatabaseService.getConversationMessages('b')).toEqual([]);
	});

	it('reads the selected sibling and full tree together even with an older active header', async () => {
		const original = makeSession('a');
		await DatabaseService.importConversations([original]);
		const parent = original.messages[0].id;
		const sibling = (timestamp: number) =>
			DatabaseService.createMessageBranch(
				{
					...original.messages[0],
					role: MessageRole.ASSISTANT,
					timestamp
				},
				parent
			);
		const first = await sibling(1);
		const second = await sibling(2);
		// A stale view points at the parent, and the newest sibling is not selected.
		conversationsStore.activeConversation = original.conv;
		await DatabaseService.updateCurrentNode('a', first.id);
		const capture = vi.spyOn(URL, 'createObjectURL');
		vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
		await conversationsStore.downloadConversation('a');
		await conversationsStore.bulkExportConversations(['a']);
		const payloads = capture.mock.calls.map(([blob]) => blob as Blob);
		expect(payloads).toHaveLength(2);
		expect(payloads[1].type).toBe('application/zip');
		await DatabaseService.bulkDeleteConversations(['a']);
		for (const [i, blob] of payloads.entries()) {
			const [copy] = await ConversationTransferService.parseImportFile(
				new File([blob], 'transfer')
			);
			expect(copy.conv.currNode).toBe(first.id);
			expect(copy.messages.map((m: { id: string }) => m.id)).toEqual([parent, first.id, second.id]);
			const result = await DatabaseService.importConversations([copy]);
			expect(result.imported).toHaveLength(i === 0 ? 1 : 0);
			expect(result.skipped).toHaveLength(i === 0 ? 0 : 1);
		}
		expect((await DatabaseService.getConversation('a'))?.currNode).toBe(first.id);
		expect(await DatabaseService.getConversationMessages('a')).toHaveLength(3);
	});
});
