#include "qfast.h"

#include <chrono>
#include <sstream>

namespace qfast {

struct Runtime::Impl {
    RuntimeConfig config;
    SessionState session;
    KvCacheState kv_cache;
    std::unordered_map<std::string, PromptCacheEntry> prompt_cache;
    bool loaded = false;
};

Runtime::Runtime() : impl_(new Impl()) {}

Runtime::~Runtime() {
    delete impl_;
}

bool Runtime::load(const RuntimeConfig& config, std::string* error) {
    if (config.pack_path.empty()) {
        if (error != nullptr) *error = "pack_path is empty";
        return false;
    }
    impl_->config = config;
    impl_->kv_cache = {};
    impl_->kv_cache.max_seq = config.max_seq;
    impl_->kv_cache.dtype = config.kv_cache_dtype;
    impl_->loaded = true;
    return true;
}

bool Runtime::prefill(const std::vector<int>& prompt_ids, std::string* error) {
    if (!impl_->loaded) {
        if (error != nullptr) *error = "runtime is not loaded";
        return false;
    }
    if (prompt_ids.empty()) {
        if (error != nullptr) *error = "prompt_ids is empty";
        return false;
    }
    if (static_cast<int>(prompt_ids.size()) > impl_->config.max_seq) {
        if (error != nullptr) *error = "prompt_ids exceeds max_seq";
        return false;
    }
    impl_->session.token_ids = prompt_ids;
    impl_->session.seq_len = static_cast<int>(prompt_ids.size());
    impl_->kv_cache.valid = false;
    impl_->kv_cache.seq_len = impl_->session.seq_len;
    return false;
}

bool Runtime::decode_one(int* token_id, std::string* error) {
    if (!impl_->loaded) {
        if (error != nullptr) *error = "runtime is not loaded";
        return false;
    }
    if (token_id == nullptr) {
        if (error != nullptr) *error = "token_id is null";
        return false;
    }
    return false;
}

bool Runtime::generate(const std::vector<int>& prompt_ids, int new_tokens, GenerateResult* result, std::string* error) {
    if (result == nullptr) {
        if (error != nullptr) *error = "result is null";
        return false;
    }
    if (new_tokens < 0) {
        if (error != nullptr) *error = "new_tokens is negative";
        return false;
    }
    auto start = std::chrono::steady_clock::now();
    if (!prefill(prompt_ids, error)) return false;
    auto after_prefill = std::chrono::steady_clock::now();

    result->token_ids.clear();
    for (int i = 0; i < new_tokens; ++i) {
        int token_id = 0;
        if (!decode_one(&token_id, error)) return false;
        result->token_ids.push_back(token_id);
    }
    auto after_decode = std::chrono::steady_clock::now();
    result->prefill_seconds = std::chrono::duration<double>(after_prefill - start).count();
    result->decode_seconds = std::chrono::duration<double>(after_decode - after_prefill).count();
    return true;
}

void Runtime::reset_sequence() {
    impl_->session.token_ids.clear();
    impl_->session.token_counts.clear();
    impl_->session.seq_len = 0;
    impl_->kv_cache.valid = false;
    impl_->kv_cache.seq_len = 0;
    impl_->kv_cache.cache_key.clear();
}

void Runtime::reset_session(const std::string& conversation_id) {
    impl_->session = {};
    impl_->session.conversation_id = conversation_id;
    impl_->kv_cache.valid = false;
    impl_->kv_cache.seq_len = 0;
    impl_->kv_cache.max_seq = impl_->config.max_seq;
    impl_->kv_cache.dtype = impl_->config.kv_cache_dtype;
}

bool Runtime::append_message(const ConversationMessage& message, std::string* error) {
    if (!impl_->loaded) {
        if (error != nullptr) *error = "runtime is not loaded";
        return false;
    }
    int next_seq = impl_->session.seq_len + static_cast<int>(message.token_ids.size());
    if (next_seq > impl_->config.max_seq) {
        if (error != nullptr) *error = "message would exceed max_seq";
        return false;
    }
    impl_->session.messages.push_back(message);
    impl_->session.token_ids.insert(
        impl_->session.token_ids.end(),
        message.token_ids.begin(),
        message.token_ids.end()
    );
    for (int token_id : message.token_ids) {
        impl_->session.token_counts[token_id] += 1;
    }
    impl_->session.seq_len = next_seq;
    impl_->kv_cache.valid = false;
    impl_->kv_cache.seq_len = next_seq;
    return true;
}

const SessionState& Runtime::session_state() const {
    return impl_->session;
}

KvCacheState Runtime::kv_cache_state() const {
    return impl_->kv_cache;
}

std::string Runtime::make_prompt_cache_key(const std::vector<int>& prefix_token_ids) const {
    uint64_t hash = 1469598103934665603ull;
    auto mix_byte = [&hash](uint8_t byte) {
        hash ^= static_cast<uint64_t>(byte);
        hash *= 1099511628211ull;
    };
    auto mix_string = [&mix_byte](const std::string& value) {
        for (unsigned char c : value) mix_byte(c);
        mix_byte(0xff);
    };
    auto mix_int = [&mix_byte](int value) {
        uint32_t v = static_cast<uint32_t>(value);
        for (int i = 0; i < 4; ++i) {
            mix_byte(static_cast<uint8_t>((v >> (i * 8)) & 0xffu));
        }
    };

    mix_string(impl_->config.model_id);
    mix_string(impl_->config.tokenizer_hash);
    mix_string(impl_->config.pack_hash);
    mix_int(impl_->config.max_seq);
    mix_int(impl_->config.kv_cache_dtype);
    for (int token_id : prefix_token_ids) mix_int(token_id);

    std::ostringstream out;
    out << "qfast-prefix-" << std::hex << hash << "-" << std::dec << prefix_token_ids.size();
    return out.str();
}

bool Runtime::register_prompt_cache(const PromptCacheEntry& entry, std::string* error) {
    if (!impl_->loaded) {
        if (error != nullptr) *error = "runtime is not loaded";
        return false;
    }
    if (entry.key.empty()) {
        if (error != nullptr) *error = "prompt cache key is empty";
        return false;
    }
    if (entry.seq_len != static_cast<int>(entry.prefix_token_ids.size())) {
        if (error != nullptr) *error = "prompt cache seq_len does not match token count";
        return false;
    }
    if (entry.model_id != impl_->config.model_id ||
        entry.tokenizer_hash != impl_->config.tokenizer_hash ||
        entry.pack_hash != impl_->config.pack_hash ||
        entry.kv_cache_dtype != impl_->config.kv_cache_dtype) {
        if (error != nullptr) *error = "prompt cache metadata does not match runtime config";
        return false;
    }
    impl_->prompt_cache[entry.key] = entry;
    return true;
}

bool Runtime::find_prompt_cache(const std::vector<int>& prefix_token_ids, PromptCacheEntry* entry) const {
    std::string key = make_prompt_cache_key(prefix_token_ids);
    auto it = impl_->prompt_cache.find(key);
    if (it == impl_->prompt_cache.end()) return false;
    if (entry != nullptr) *entry = it->second;
    return true;
}

ContextReusePlan Runtime::plan_context_reuse(const std::vector<int>& token_ids) const {
    ContextReusePlan plan;
    int best = 0;
    const PromptCacheEntry* best_entry = nullptr;
    for (const auto& item : impl_->prompt_cache) {
        const PromptCacheEntry& entry = item.second;
        if (!entry.has_gpu_state) continue;
        if (entry.prefix_token_ids.size() > token_ids.size()) continue;
        bool matches = true;
        for (size_t i = 0; i < entry.prefix_token_ids.size(); ++i) {
            if (entry.prefix_token_ids[i] != token_ids[i]) {
                matches = false;
                break;
            }
        }
        if (matches && entry.seq_len > best) {
            best = entry.seq_len;
            best_entry = &entry;
        }
    }
    if (best_entry != nullptr) {
        plan.prompt_cache_hit = true;
        plan.prompt_cache_key = best_entry->key;
        plan.reused_tokens = best_entry->seq_len;
    }
    plan.replay_token_ids.assign(token_ids.begin() + plan.reused_tokens, token_ids.end());
    return plan;
}

bool Runtime::restore_from_tokens(const std::vector<int>& token_ids, std::string* error) {
    if (!impl_->loaded) {
        if (error != nullptr) *error = "runtime is not loaded";
        return false;
    }
    if (static_cast<int>(token_ids.size()) > impl_->config.max_seq) {
        if (error != nullptr) *error = "token history exceeds max_seq";
        return false;
    }
    ContextReusePlan plan = plan_context_reuse(token_ids);
    impl_->session.token_ids = token_ids;
    impl_->session.seq_len = static_cast<int>(token_ids.size());
    impl_->session.token_counts.clear();
    for (int token_id : token_ids) impl_->session.token_counts[token_id] += 1;
    impl_->kv_cache.valid = plan.prompt_cache_hit;
    impl_->kv_cache.seq_len = plan.reused_tokens;
    impl_->kv_cache.cache_key = plan.prompt_cache_key;
    return true;
}

}  // namespace qfast

extern "C" {

void* qfast_runtime_create() {
    return new qfast::Runtime();
}

void qfast_runtime_destroy(void* handle) {
    delete static_cast<qfast::Runtime*>(handle);
}

int qfast_runtime_load(
    void* handle,
    const char* pack_path,
    const char* model_id,
    const char* tokenizer_hash,
    const char* pack_hash,
    int max_seq,
    int vocab_rows,
    int kv_cache_dtype
) {
    if (handle == nullptr || pack_path == nullptr) return 1;
    qfast::RuntimeConfig config;
    config.pack_path = pack_path;
    config.model_id = model_id == nullptr ? "" : model_id;
    config.tokenizer_hash = tokenizer_hash == nullptr ? "" : tokenizer_hash;
    config.pack_hash = pack_hash == nullptr ? "" : pack_hash;
    config.max_seq = max_seq;
    config.vocab_rows = vocab_rows;
    config.kv_cache_dtype = kv_cache_dtype;
    std::string error;
    return static_cast<qfast::Runtime*>(handle)->load(config, &error) ? 0 : 2;
}

int qfast_runtime_reset_session(void* handle, const char* conversation_id) {
    if (handle == nullptr) return 1;
    static_cast<qfast::Runtime*>(handle)->reset_session(conversation_id == nullptr ? "" : conversation_id);
    return 0;
}

int qfast_runtime_append_message(
    void* handle,
    const char* message_id,
    int role,
    const char* text,
    const int* token_ids,
    int token_count
) {
    if (handle == nullptr || token_count < 0) return 1;
    if (token_count > 0 && token_ids == nullptr) return 2;
    qfast::ConversationMessage message;
    message.id = message_id == nullptr ? "" : message_id;
    message.text = text == nullptr ? "" : text;
    switch (role) {
        case 0: message.role = qfast::MessageRole::System; break;
        case 1: message.role = qfast::MessageRole::User; break;
        case 2: message.role = qfast::MessageRole::Assistant; break;
        case 3: message.role = qfast::MessageRole::Tool; break;
        default: message.role = qfast::MessageRole::User; break;
    }
    message.token_ids.assign(token_ids, token_ids + token_count);
    std::string error;
    return static_cast<qfast::Runtime*>(handle)->append_message(message, &error) ? 0 : 3;
}

int qfast_runtime_restore_from_tokens(void* handle, const int* token_ids, int token_count) {
    if (handle == nullptr || token_count < 0) return 1;
    if (token_count > 0 && token_ids == nullptr) return 2;
    std::vector<int> ids(token_ids, token_ids + token_count);
    std::string error;
    return static_cast<qfast::Runtime*>(handle)->restore_from_tokens(ids, &error) ? 0 : 3;
}

int qfast_runtime_register_prompt_cache(void* handle, const int* token_ids, int token_count) {
    if (handle == nullptr || token_count <= 0 || token_ids == nullptr) return 1;
    auto* runtime = static_cast<qfast::Runtime*>(handle);
    std::vector<int> ids(token_ids, token_ids + token_count);
    qfast::PromptCacheEntry entry;
    entry.key = runtime->make_prompt_cache_key(ids);
    entry.prefix_token_ids = ids;
    entry.seq_len = token_count;
    entry.has_gpu_state = false;
    const qfast::SessionState& state = runtime->session_state();
    (void)state;
    qfast::RuntimeConfig default_config;
    // Metadata validation is handled by the C++ registration path, so C callers
    // should use qfast_runtime_register_prompt_cache_with_meta for durable caches.
    return 4;
}

int qfast_runtime_register_prompt_cache_with_meta(
    void* handle,
    const int* token_ids,
    int token_count,
    const char* model_id,
    const char* tokenizer_hash,
    const char* pack_hash,
    int kv_cache_dtype,
    int has_gpu_state
) {
    if (handle == nullptr || token_count <= 0 || token_ids == nullptr) return 1;
    auto* runtime = static_cast<qfast::Runtime*>(handle);
    std::vector<int> ids(token_ids, token_ids + token_count);
    qfast::PromptCacheEntry entry;
    entry.key = runtime->make_prompt_cache_key(ids);
    entry.model_id = model_id == nullptr ? "" : model_id;
    entry.tokenizer_hash = tokenizer_hash == nullptr ? "" : tokenizer_hash;
    entry.pack_hash = pack_hash == nullptr ? "" : pack_hash;
    entry.prefix_token_ids = ids;
    entry.seq_len = token_count;
    entry.kv_cache_dtype = kv_cache_dtype;
    entry.has_gpu_state = has_gpu_state != 0;
    std::string error;
    return runtime->register_prompt_cache(entry, &error) ? 0 : 2;
}

int qfast_runtime_plan_context_reuse(
    void* handle,
    const int* token_ids,
    int token_count,
    int* prompt_cache_hit,
    int* reused_tokens
) {
    if (handle == nullptr || token_count < 0 || prompt_cache_hit == nullptr || reused_tokens == nullptr) return 1;
    if (token_count > 0 && token_ids == nullptr) return 2;
    std::vector<int> ids(token_ids, token_ids + token_count);
    qfast::ContextReusePlan plan = static_cast<qfast::Runtime*>(handle)->plan_context_reuse(ids);
    *prompt_cache_hit = plan.prompt_cache_hit ? 1 : 0;
    *reused_tokens = plan.reused_tokens;
    return 0;
}

int qfast_runtime_session_seq_len(void* handle) {
    if (handle == nullptr) return -1;
    return static_cast<qfast::Runtime*>(handle)->session_state().seq_len;
}

int qfast_runtime_kv_cache_seq_len(void* handle) {
    if (handle == nullptr) return -1;
    return static_cast<qfast::Runtime*>(handle)->kv_cache_state().seq_len;
}

int qfast_runtime_kv_cache_valid(void* handle) {
    if (handle == nullptr) return 0;
    return static_cast<qfast::Runtime*>(handle)->kv_cache_state().valid ? 1 : 0;
}

}  // extern "C"
