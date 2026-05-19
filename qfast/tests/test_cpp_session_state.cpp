#include "qfast/runtime/qfast.h"

#include <iostream>
#include <string>
#include <vector>

namespace {

void require(bool ok, const std::string& message) {
    if (!ok) {
        std::cerr << message << "\n";
        std::exit(1);
    }
}

}  // namespace

int main() {
    qfast::Runtime runtime;
    qfast::RuntimeConfig config;
    config.pack_path = "qfast/qwen35_4b.qfast";
    config.model_id = "Qwen3.5-4B";
    config.tokenizer_hash = "tokenizer-test";
    config.pack_hash = "pack-test";
    config.max_seq = 32;
    config.kv_cache_dtype = 0;

    std::string error;
    require(runtime.load(config, &error), "load failed: " + error);
    runtime.reset_session("conv-1");

    qfast::ConversationMessage user;
    user.id = "m1";
    user.role = qfast::MessageRole::User;
    user.text = "hello";
    user.token_ids = {10, 11, 12};
    require(runtime.append_message(user, &error), "append user failed: " + error);

    qfast::ConversationMessage assistant;
    assistant.id = "m2";
    assistant.role = qfast::MessageRole::Assistant;
    assistant.text = "hi";
    assistant.token_ids = {20, 21};
    require(runtime.append_message(assistant, &error), "append assistant failed: " + error);

    const qfast::SessionState& state = runtime.session_state();
    require(state.conversation_id == "conv-1", "conversation id mismatch");
    require(state.messages.size() == 2, "message count mismatch");
    require(state.seq_len == 5, "seq_len mismatch");
    require((state.token_ids == std::vector<int>{10, 11, 12, 20, 21}), "token history mismatch");

    std::vector<int> prefix = {10, 11, 12};
    qfast::PromptCacheEntry entry;
    entry.key = runtime.make_prompt_cache_key(prefix);
    entry.model_id = config.model_id;
    entry.tokenizer_hash = config.tokenizer_hash;
    entry.pack_hash = config.pack_hash;
    entry.prefix_token_ids = prefix;
    entry.seq_len = static_cast<int>(prefix.size());
    entry.kv_cache_dtype = config.kv_cache_dtype;
    entry.has_gpu_state = true;
    require(runtime.register_prompt_cache(entry, &error), "register prompt cache failed: " + error);

    qfast::PromptCacheEntry found;
    require(runtime.find_prompt_cache(prefix, &found), "prompt cache lookup missed");
    require(found.key == entry.key, "prompt cache key mismatch");

    qfast::ContextReusePlan plan = runtime.plan_context_reuse({10, 11, 12, 20, 21, 22});
    require(plan.prompt_cache_hit, "context reuse missed prompt cache");
    require(plan.reused_tokens == 3, "context reuse prefix length mismatch");
    require((plan.replay_token_ids == std::vector<int>{20, 21, 22}), "context replay tail mismatch");

    require(runtime.restore_from_tokens({10, 11, 12, 20, 21, 22}, &error), "restore failed: " + error);
    qfast::KvCacheState kv = runtime.kv_cache_state();
    require(kv.valid, "kv cache should be valid for reused prefix");
    require(kv.seq_len == 3, "kv cache reused length mismatch");

    std::cout << "mode: qfast-cpp-session-state-test\n";
    std::cout << "seq_len: " << runtime.session_state().seq_len << "\n";
    std::cout << "reused_tokens: " << plan.reused_tokens << "\n";
    return 0;
}
