#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qfast {

struct RuntimeConfig {
    std::string pack_path;
    std::string model_id;
    std::string tokenizer_hash;
    std::string pack_hash;
    int max_seq = 4096;
    int vocab_rows = 248320;
    int kv_cache_dtype = 0;  // 0=bf16, 1=fp32.
};

struct GenerateResult {
    std::vector<int> token_ids;
    double prefill_seconds = 0.0;
    double decode_seconds = 0.0;
};

enum class MessageRole {
    System,
    User,
    Assistant,
    Tool,
};

struct ConversationMessage {
    std::string id;
    MessageRole role = MessageRole::User;
    std::string text;
    std::vector<int> token_ids;
};

struct SessionState {
    std::string conversation_id;
    std::vector<ConversationMessage> messages;
    std::vector<int> token_ids;
    std::unordered_map<int, int> token_counts;
    int seq_len = 0;
};

struct KvCacheState {
    bool valid = false;
    int seq_len = 0;
    int max_seq = 0;
    int dtype = 0;
    std::string cache_key;
};

struct PromptCacheEntry {
    std::string key;
    std::string model_id;
    std::string tokenizer_hash;
    std::string pack_hash;
    std::vector<int> prefix_token_ids;
    int seq_len = 0;
    int kv_cache_dtype = 0;
    bool has_gpu_state = false;
};

struct ContextReusePlan {
    bool prompt_cache_hit = false;
    std::string prompt_cache_key;
    int reused_tokens = 0;
    std::vector<int> replay_token_ids;
};

class Runtime {
public:
    Runtime();
    ~Runtime();

    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

    bool load(const RuntimeConfig& config, std::string* error);
    bool prefill(const std::vector<int>& prompt_ids, std::string* error);
    bool decode_one(int* token_id, std::string* error);
    bool generate(const std::vector<int>& prompt_ids, int new_tokens, GenerateResult* result, std::string* error);
    void reset_sequence();

    void reset_session(const std::string& conversation_id);
    bool append_message(const ConversationMessage& message, std::string* error);
    const SessionState& session_state() const;
    KvCacheState kv_cache_state() const;

    std::string make_prompt_cache_key(const std::vector<int>& prefix_token_ids) const;
    bool register_prompt_cache(const PromptCacheEntry& entry, std::string* error);
    bool find_prompt_cache(const std::vector<int>& prefix_token_ids, PromptCacheEntry* entry) const;
    ContextReusePlan plan_context_reuse(const std::vector<int>& token_ids) const;
    bool restore_from_tokens(const std::vector<int>& token_ids, std::string* error);

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace qfast
