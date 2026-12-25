// Greedy decoding of independent passages with llama.cpp b6500 (CPU).
#include "llama.h"
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

constexpr int parallel = 12, limit = 512, stride = 16384;
struct Engine {
    llama_model *model;
    llama_context *ctx;
    ~Engine() {
        if (ctx) llama_free(ctx);
        llama_model_free(model);
    }
};

extern "C" Engine *open_copy(const char *file, int threads) {
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto model = llama_model_load_from_file(file, mp);
    if (!model) return nullptr;
    auto cp = llama_context_default_params();
    cp.n_ctx = parallel * limit;
    cp.n_batch = cp.n_ubatch = limit;
    cp.n_seq_max = parallel;
    cp.kv_unified = true;
    cp.n_threads = cp.n_threads_batch = threads;
    auto engine = new Engine{model, llama_init_from_model(model, cp)};
    if (!engine->ctx) { delete engine; return nullptr; }
    return engine;
}

extern "C" void close_copy(Engine *engine) { delete engine; }

struct Batch {
    llama_batch b = llama_batch_init(limit, 0, 1);
    ~Batch() { llama_batch_free(b); }
    void add(int seq, int token, int pos, bool logits) {
        int i = b.n_tokens++;
        b.token[i] = token;
        b.pos[i] = pos;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = seq;
        b.logits[i] = logits;
    }
};

extern "C" int copy_batch(Engine *engine, int n, const char **inputs, int cap,
                          char *output, int *counts) {
    if (n < 1 || n > parallel || cap <= 0 || cap >= limit) return -1;
    auto ctx = engine->ctx;
    auto vocab = llama_model_get_vocab(engine->model);
    int size = llama_vocab_n_tokens(vocab);
    llama_memory_clear(llama_get_memory(ctx), true);
    std::vector<int> pos(n), next(n);
    std::vector<std::string> results(n);
    Batch batch;
    auto choose = [&](int i, int index) {
        auto scores = llama_get_logits_ith(ctx, index);
        next[i] = std::max_element(scores, scores + size) - scores;
    };
    for (int i = 0; i < n; ++i) {
        llama_token tokens[limit];
        pos[i] = llama_tokenize(vocab, inputs[i], strlen(inputs[i]), tokens, limit, true, true);
        if (pos[i] <= 0 || pos[i] + cap > limit) return -2;
        batch.b.n_tokens = 0;
        for (int j = 0; j < pos[i]; ++j) batch.add(i, tokens[j], j, j == pos[i]-1);
        if (llama_decode(ctx, batch.b)) return -3;
        choose(i, -1);
        counts[i] = 0;
    }
    for (int step = 0; step < cap; ++step) {
        batch.b.n_tokens = 0;
        for (int i = 0; i < n; ++i) {
            if (llama_vocab_is_eog(vocab, next[i])) continue;
            char buf[1024];
            int len = llama_token_to_piece(vocab, next[i], buf, sizeof(buf), 0, false);
            if (len < 0 || results[i].size() + len >= stride) return -4;
            results[i].append(buf, len);
            ++counts[i];
            batch.add(i, next[i], pos[i]++, true);
        }
        if (!batch.b.n_tokens || step + 1 == cap) break;
        if (llama_decode(ctx, batch.b)) return -5;
        for (int j = 0; j < batch.b.n_tokens; ++j) choose(batch.b.seq_id[j][0], j);
    }
    for (int i = 0; i < n; ++i) std::memcpy(output + stride*i, results[i].c_str(), results[i].size()+1);
    return 0;
}
