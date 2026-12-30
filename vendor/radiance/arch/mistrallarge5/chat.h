/* NemoChonk-Nano (Mistral Tekken v15) reply format: [THINK]...[/THINK] and
 * [TOOL_CALLS]NAME[ARGS]{json}.
 *
 * The grammar vLLM's MistralParser reads (vllm/parser/mistral.py, spec mtp_vision_io.md section 5):
 *
 *   reply     := [ "[THINK]" reasoning "[/THINK]" ] content? tool_call*  "</s>"
 *   tool_call := "[TOOL_CALLS]" NAME "[ARGS]" json_object
 *
 *   * The model writes its own [THINK]; the template writes no generation prompt
 *     (deploy/chat-templates/mistrallarge5.jinja), so the reply starts outside the block.
 *   * [TOOL_CALLS] inside an unclosed block ends it (parser:241-245): a reasoning break.
 *   * Parallel calls are back to back, each opened by its own [TOOL_CALLS] (parser:285-289); a
 *     call has no close of its own, so the object's closing brace ends it.
 *   * Arguments are one JSON object (ChatArgs::Object, no dialect).
 *   * No [CALL_ID] in v15 output (mistral_common InstructTokenizerV13 dropped it); the server
 *     makes the ids.
 *
 * [THINK], [/THINK], [TOOL_CALLS] and [ARGS] are special tokens (ids 34, 35, 9, 32); naming them
 * here is what makes the decoder render them as text for the parser (chatfmt.h,
 * chat_format_markers).
 *
 * The plugin exports this (mistrallarge5.cpp) with
 *
 *   inline const RadChatFormat* chat_format(const RadModelMeta*) { return mistrallarge5_chat_format(); }
 *   RAD_ARCH_CHAT_FORMAT(mistrallarge5)
 *
 * tests/mistrallarge5_chat_test.cpp checks it against the template and real replies. */
#pragma once
#include "rad_builder.h"

namespace mistrallarge5 {

inline const RadChatFormat* mistrallarge5_chat_format() {
    static const char* const triggers[] = { "[TOOL_CALLS]" };
    static const RadChatFormat f = [] {
        RadChatFormat x{};
        x.struct_size = sizeof(x);
        x.name = "plugin:mistrallarge5";
        x.reasoning_open = "[THINK]";
        x.reasoning_close = "[/THINK]";
        x.reasoning_breaks = triggers;
        x.n_reasoning_breaks = 1;
        x.reasoning_in_prompt = RAD_CHAT_THINK_NEVER;
        x.name_prefix = "[TOOL_CALLS]";
        x.name_suffix = "[ARGS]";
        x.call_end = "";
        x.string_value = RAD_CHAT_VALUE_RAW;
        x.other_value = RAD_CHAT_VALUE_JSON;
        x.value_newlines = 0;
        x.triggers = triggers;
        x.n_triggers = 1;
        x.args_form = RAD_CHAT_ARGS_OBJECT;
        return x;
    }();
    return &f;
}

/* The plugin's chat format for every model of the family (the same grammar for Nano and Flash). */
inline const RadChatFormat* chat_format(const RadModelMeta*) { return mistrallarge5_chat_format(); }

}  /* namespace mistrallarge5 */
