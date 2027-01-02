<script lang="ts">
	import ChatScreenActionScrollDown from './ChatScreenActionScrollDown.svelte';
	import ChatScreenDialogsAndAlerts from './ChatScreenDialogsAndAlerts.svelte';
	import ChatScreenGreeting from './ChatScreenGreeting.svelte';
	import { AlertTriangle } from '@lucide/svelte';
	import { page } from '$app/state';
	import {
		ChatMessages,
		ChatScreenDragOverlay,
		ChatScreenForm,
		ChatScreenServerError,
		ChatScreenStreamResumeStatus,
		DialogConfirmation,
		ServerLoadingSplash
	} from '$lib/components/app';
	import { LANDING_SETTLE_MAX_MS, LANDING_STABLE_FRAMES, ROUTES } from '$lib/constants';
	import { createAutoScrollController } from '$lib/hooks/use-auto-scroll.svelte';
	import { useChatScreenActiveModel } from '$lib/hooks/use-chat-screen-active-model.svelte';
	import { useChatScreenDragAndDrop } from '$lib/hooks/use-chat-screen-drag-and-drop.svelte';
	import { useChatScreenFileUpload } from '$lib/hooks/use-chat-screen-file-upload.svelte';
	import { useChatScreenScroll } from '$lib/hooks/use-chat-screen-scroll.svelte';
	import { useKeyboardShortcuts } from '$lib/hooks/use-keyboard-shortcuts.svelte';
	import { DatabaseService } from '$lib/services/database.service';
	import {
		chatStore,
		conversationsStore,
		deviceStore,
		draftMessagesStore,
		serverStore,
		settingsStore,
		toolsStore
	} from '$lib/stores';
	import {
		applyToolsChange,
		diffToolsSnapshot,
		estimateReprocessCost,
		formatReprocessCost,
		parseToolsSnapshot,
		REPROCESS_WARN_TOKENS
	} from '$lib/utils';
	import { parseFilesToMessageExtras } from '$lib/utils/browser-only';
	import { onDestroy, onMount, tick } from 'svelte';
	import { toast } from 'svelte-sonner';

	let { showCenteredEmpty = false } = $props();

	let disableAutoScroll = $derived(
		Boolean(settingsStore.config.disableAutoScroll) || deviceStore.isMobile
	);
	let isMobileUserScrolledUp = $state(false);
	let mobileScrollDownHint = $state(false);
	let mobileScrollDownHintLockedUntil = $state(0);
	let emptyFileNames = $state<string[]>([]);
	let initialMessage = $state('');
	let showDeleteDialog = $state(false);
	let showEmptyFileDialog = $state(false);
	let isEmpty = $derived(
		showCenteredEmpty && conversationsStore.activeMessages.length === 0 && !chatStore.isLoading
	);
	let activeErrorDialog = $derived(chatStore.errorDialogState);
	let isServerLoading = $derived(serverStore.loading);
	let hasPropsError = $derived(!!serverStore.error);
	let isCurrentConversationLoading = $derived(chatStore.isLoading || chatStore.isStreaming());
	let chatFormBottomPosition = $derived.by(() => {
		if (!deviceStore.isMobile) return '1rem';

		if (deviceStore.isStandalone) return '1.5rem';

		if (deviceStore.isIOSSafari) return '0.25rem';

		return '0.5rem';
	});

	const autoScroll = createAutoScrollController();
	const scroll = useChatScreenScroll(autoScroll);
	const activeModel = useChatScreenActiveModel();
	const fileUpload = useChatScreenFileUpload({
		activeModelId: () => activeModel.activeModelId,
		capabilities: () => ({
			hasAudio: activeModel.hasAudioModality,
			hasVideo: activeModel.hasVideoModality,
			hasVision: activeModel.hasVisionModality
		})
	});
	const dragAndDrop = useChatScreenDragAndDrop({
		onDrop: fileUpload.handleFileUpload
	});
	const { handleKeydown } = useKeyboardShortcuts({
		deleteActiveConversation: () => {
			if (conversationsStore.activeConversation) {
				showDeleteDialog = true;
			}
		}
	});

	function handleMobileScroll() {
		if (!deviceStore.isMobile) return;

		const container = scroll.chatScrollContainer;

		if (!container) return;

		const distanceFromBottom =
			container.scrollHeight - container.clientHeight - container.scrollTop;

		isMobileUserScrolledUp = distanceFromBottom > 300;
	}

	async function handleDeleteConfirm() {
		const conversation = conversationsStore.activeConversation;

		if (conversation) {
			await conversationsStore.deleteConversation(conversation.id);
		}

		showDeleteDialog = false;
	}

	// a conversation sends the tool list it started with (see the agentic flow); a change the user made
	// (tools enabled / disabled for it) is applied only after a confirmation that shows its cost
	let showToolsDialog = $state(false);
	let toolsDialogText = $state('');
	let resolveToolsDialog: ((apply: boolean) => void) | null = null;

	/** Settle a tool change of the active conversation before a send. */
	async function settleToolsChange(): Promise<void> {
		const convId = conversationsStore.activeConversation?.id;

		if (!convId) return;

		// another tab may have changed the snapshot: decide on the persisted one, and replace it only
		// if it is still the one the decision was made on (compare-and-swap), else decide again
		for (let attempt = 0; attempt < 3; attempt++) {
			const conv = await DatabaseService.getConversation(convId);
			const snapshot = parseToolsSnapshot(conv?.toolsSnapshot);

			if (!conv || snapshot === null) return;

			const current = toolsStore.getEnabledToolsForLLM(
				new Set(conversationsStore.preferences.getDisabledTools()),
				new Set(conversationsStore.preferences.getDisabledToolCategories())
			);
			const available = new Set(toolsStore.allTools.map((e) => e.definition.function.name));
			const change = diffToolsSnapshot(snapshot, current, available);

			if (!change || change.key === conv.toolsDeclinedKey) return;

			const cost = estimateReprocessCost(conversationsStore.activeMessages);

			let apply = true;

			if (cost && cost.tokens >= REPROCESS_WARN_TOKENS) {
				const parts = [
					change.added.length ? `added: ${change.added.join(', ')}` : '',
					change.removed.length ? `removed: ${change.removed.join(', ')}` : ''
				].filter(Boolean);

				toolsDialogText =
					`The tools of this conversation changed (${parts.join('; ')}). The tool list is the ` +
					`start of every request, so applying it makes the model re-read the whole ` +
					`conversation (${formatReprocessCost(cost)}). Keeping the previous tools costs nothing.`;
				showToolsDialog = true;
				apply = await new Promise<boolean>((resolve) => (resolveToolsDialog = resolve));
			}

			const updates = apply
				? {
						toolsDeclinedKey: undefined,
						toolsSnapshot: JSON.stringify(applyToolsChange(snapshot, current, change))
					}
				: { toolsDeclinedKey: change.key };
			const done = await DatabaseService.updateConversationIf(
				convId,
				(c) => c.toolsSnapshot === conv.toolsSnapshot,
				updates
			);

			if (!done) continue;

			if (conversationsStore.activeConversation?.id === convId) {
				conversationsStore.activeConversation = {
					...conversationsStore.activeConversation,
					...updates
				};
			}

			return;
		}
	}

	function closeToolsDialog(apply: boolean) {
		showToolsDialog = false;
		resolveToolsDialog?.(apply);
		resolveToolsDialog = null;
	}

	async function handleSendMessage(message: string, files?: ChatUploadedFile[]): Promise<boolean> {
		const originId = conversationsStore.activeConversation?.id;
		const plainFiles = files ? $state.snapshot(files) : undefined;
		const result = plainFiles
			? await parseFilesToMessageExtras(plainFiles, activeModel.activeModelId ?? undefined)
			: undefined;

		if (result?.emptyFiles && result.emptyFiles.length > 0) {
			emptyFileNames = result.emptyFiles;
			showEmptyFileDialog = true;

			if (files) {
				const emptyFileNamesSet = new Set(result.emptyFiles);

				fileUpload.uploadedFiles = fileUpload.uploadedFiles.filter(
					(file) => !emptyFileNamesSet.has(file.name)
				);
			}

			return false;
		}

		await settleToolsChange();

		// the user switched conversations while the tool confirmation was open: the message belongs to
		// the conversation it was written in - keep it as that one's draft, send nothing here
		if (conversationsStore.activeConversation?.id !== originId) {
			draftMessagesStore.saveDraftMessage(originId, message, files ?? []);

			return true;
		}

		// W1: compact first when the reserve would not stay free. The message stays bound to the
		// conversation it was written in: a failed / cancelled compaction leaves it in the input
		// box (or the draft of that conversation when another one is open now)
		if (originId) {
			const gate = chatStore.sendGate(originId, message, result?.extras);

			if (gate === 'blocked') {
				toast.warning(
					'This message would exceed the available context. Shorten it or compact first.'
				);

				return false;
			}

			if (gate === 'compact') {
				const compacted = await chatStore.compactConversation(originId, { auto: true });
				const target = 'convId' in compacted ? compacted.convId : originId;

				if (conversationsStore.activeConversation?.id !== target) {
					draftMessagesStore.saveDraftMessage(target, message, plainFiles ?? []);

					return true;
				}

				if (!('convId' in compacted)) return false;

				// Avoid starting a second compaction inside sendMessage. Keep the editor intact.
				if (chatStore.sendGate(target, message, result?.extras, true) !== 'send') {
					draftMessagesStore.saveDraftMessage(target, message, plainFiles ?? []);
					toast.warning('Cannot send after compaction. Check the context and attachments.');

					return false;
				}
			}
		}

		handleSendLikeScroll();

		const refused = await chatStore.sendMessage(message, result?.extras, plainFiles);

		if (refused?.unsent) return conversationsStore.activeConversation?.id !== refused.convId;

		return true;
	}

	let lastScrolledConversationId: string | null = null;

	// Lands at the bottom of a conversation the first time its messages
	// render, whether the route comes from another conversation or from a
	// non-conversation route. The page keeps growing after the first pin
	// without DOM mutations (content-visibility size realizations, syntax
	// highlight passes), so the instant pin repeats every frame until the
	// height settles, bailing out on user scroll or conversation change.
	async function handleMessagesReady(messageCount: number) {
		if (messageCount === 0) return;

		const id = conversationsStore.activeConversation?.id ?? null;

		if (!id || id === lastScrolledConversationId) return;

		lastScrolledConversationId = id;
		await tick();
		autoScroll.scrollToBottom();

		const container = scroll.chatScrollContainer;

		if (!container) return;

		const started = performance.now();

		let stableFrames = 0;
		let lastHeight = container.scrollHeight;

		const settle = () => {
			if (autoScroll.userScrolledUp) return;

			if (conversationsStore.activeConversation?.id !== id) return;

			autoScroll.scrollToBottom();
			const height = container.scrollHeight;

			stableFrames = height === lastHeight ? stableFrames + 1 : 0;
			lastHeight = height;

			if (stableFrames >= LANDING_STABLE_FRAMES) return;

			if (performance.now() - started > LANDING_SETTLE_MAX_MS) return;

			requestAnimationFrame(settle);
		};

		requestAnimationFrame(settle);
	}

	function handleSendLikeScroll() {
		if (!deviceStore.isMobile) {
			autoScroll.enable();
		}

		setTimeout(() => {
			const container = scroll.chatScrollContainer;

			if (!container) return;

			const lastUserBubble = container.querySelector(
				'.chat-message:nth-last-child(2) .chat-message-user .chat-message-user-bubble'
			) as HTMLElement | null;

			if (deviceStore.isMobile) {
				// Keep the last user message bubble just above the input on mobile
				const bubbleHeight = lastUserBubble?.scrollHeight ?? 0;
				const baseHeight = container.scrollHeight - innerHeight;

				container.scrollTo({
					behavior: 'smooth',
					top: bubbleHeight > 0 ? baseHeight - bubbleHeight : baseHeight
				});
			} else if (lastUserBubble) {
				// On desktop, place the last user message near the top of the viewport
				const topPadding = 24;
				const bubbleRect = lastUserBubble.getBoundingClientRect();

				container.scrollTo({
					behavior: 'smooth',
					top: Math.max(0, container.scrollTop + bubbleRect.top - topPadding)
				});
			} else {
				autoScroll.scrollToBottom();
			}
		}, 100);

		if (deviceStore.isMobile) {
			autoScroll.setDisabled(disableAutoScroll);
			mobileScrollDownHint = true;
			mobileScrollDownHintLockedUntil = Date.now() + 500;
		}
	}

	function handleErrorDialogOpenChange(open: boolean) {
		if (!open) {
			chatStore.dismissErrorDialog();
		}
	}

	async function handleSystemPromptAdd(draft: { message: string; files: ChatUploadedFile[] }) {
		if (draft.message || draft.files.length > 0) {
			chatStore.savePendingDraft(draft.message, draft.files);
		}

		await chatStore.addSystemPrompt();
	}

	$effect(() => {
		const shouldDisableAutoScroll =
			settingsStore.config.disableAutoScroll ||
			(deviceStore.isMobile && isCurrentConversationLoading);

		autoScroll.setDisabled(shouldDisableAutoScroll);

		if (!shouldDisableAutoScroll) {
			autoScroll.enable();
		}
	});

	onMount(() => {
		const pendingDraft = chatStore.consumePendingDraft();

		if (pendingDraft) {
			initialMessage = pendingDraft.message;
			fileUpload.uploadedFiles = pendingDraft.files;
		}

		autoScroll.startObserving();

		if (!disableAutoScroll) {
			autoScroll.enable();
		}

		if (deviceStore.isMobile && isCurrentConversationLoading) {
			mobileScrollDownHint = true;
			mobileScrollDownHintLockedUntil = Date.now() + 500;
		}

		handleMobileScroll();
	});

	onDestroy(() => autoScroll.destroy());
</script>

{#if dragAndDrop.isDragOver}
	<ChatScreenDragOverlay />
{/if}

<svelte:window
	onkeydown={handleKeydown}
	onscroll={(e) => {
		scroll.handleScroll(e);
		handleMobileScroll();

		if (e.isTrusted && Date.now() > mobileScrollDownHintLockedUntil) {
			mobileScrollDownHint = false;
		}
	}}
/>

{#if isServerLoading}
	<ServerLoadingSplash />
{:else}
	<div
		style:--chat-form-bottom-position={chatFormBottomPosition}
		class="chat-screen flex grow flex-col min-h-[calc(100dvh-1rem)] md:min-h-[calc(100dvh-1rem-var(--chat-tabs-offset,0px))] px-4 md:py-0 pt-12 pb-48 md:pb-4"
		ondragenter={dragAndDrop.dragHandlers.dragenter}
		ondragleave={dragAndDrop.dragHandlers.dragleave}
		ondragover={dragAndDrop.dragHandlers.dragover}
		ondrop={dragAndDrop.dragHandlers.drop}
		role="main"
	>
		{#if !isEmpty}
			<ChatMessages
				messages={conversationsStore.activeMessages}
				onMessagesReady={handleMessagesReady}
				onUserAction={() => {
					handleSendLikeScroll();
				}}
			/>
		{/if}

		<div
			style:padding-top={!isEmpty ? 'var(--chat-form-padding-top)' : undefined}
			class={[
				'pointer-events-none md:sticky fixed  mt-auto transition-all duration-200',
				deviceStore.isStandalone
					? 'bottom-6 right-4 left-4'
					: deviceStore.isIOSSafari
						? 'bottom-1 left-2 right-2'
						: 'bottom-2 right-2 left-2',
				isEmpty ? 'md:bottom-[calc(50dvh-7rem)] 2xl:bottom-[calc(50dvh-4rem)]' : 'md:bottom-4'
			]}
		>
			<ChatScreenGreeting {isEmpty} />

			<ChatScreenServerError />

			{#if page.params.id}
				<ChatScreenStreamResumeStatus />
			{/if}

			<div class="pointer-events-none flex flex-col gap-6 items-center w-full">
				{#if (deviceStore.isMobile ? mobileScrollDownHint || isMobileUserScrolledUp : autoScroll.userScrolledUp) && page.url.hash.includes(ROUTES.CHAT) && page.params.id}
					<ChatScreenActionScrollDown
						onclick={() => {
							mobileScrollDownHint = false;
							scroll.chatScrollContainer?.scrollTo({
								behavior: 'smooth',
								top: scroll.chatScrollContainer.scrollHeight
							});
						}}
					/>
				{/if}
			</div>

			<ChatScreenForm
				bind:uploadedFiles={fileUpload.uploadedFiles}
				class="pointer-events-auto conversation-chat-form"
				disabled={hasPropsError || chatStore.isEditing()}
				{initialMessage}
				isLoading={isCurrentConversationLoading}
				onFileRemove={fileUpload.handleFileRemove}
				onFileUpload={fileUpload.handleFileUpload}
				onSend={handleSendMessage}
				onStop={() => chatStore.stopGeneration()}
				onSystemPromptAdd={handleSystemPromptAdd}
			/>
		</div>
	</div>
{/if}

<DialogConfirmation
	bind:open={showToolsDialog}
	cancelText="Keep previous tools"
	confirmText="Apply the new tools"
	description={toolsDialogText}
	icon={AlertTriangle}
	onCancel={() => closeToolsDialog(false)}
	onConfirm={() => closeToolsDialog(true)}
	title="Apply the changed tools?"
	variant="destructive"
/>

<ChatScreenDialogsAndAlerts
	{activeErrorDialog}
	{emptyFileNames}
	{fileUpload}
	{handleDeleteConfirm}
	{handleErrorDialogOpenChange}
	{showDeleteDialog}
	{showEmptyFileDialog}
/>
