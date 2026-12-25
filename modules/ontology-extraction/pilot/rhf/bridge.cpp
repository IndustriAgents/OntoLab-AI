// CPU bridge for llama.cpp b6500. One shared prefix, one isolated sequence per RHF query.
#include "llama.h"
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int capacity = 1024, queries = 16;
struct Runner {
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    llama_adapter_lora *adapter = nullptr;
    std::string input, residual;
    std::vector<float> z, h;
    ~Runner() {
        if (ctx) llama_free(ctx);
        if (adapter) llama_adapter_lora_free(adapter);
        if (model) llama_model_free(model);
    }
};
bool capture(ggml_tensor *t, bool ask, void *ptr) {
    auto &r = *static_cast<Runner *>(ptr);
    auto *dest = t->name == r.input ? &r.z : t->name == r.residual ? &r.h : nullptr;
    if (ask) return dest != nullptr;
    if (!dest || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return false;
    dest->resize(ggml_nelements(t));
    ggml_backend_tensor_get(t, dest->data(), 0, ggml_nbytes(t));
    return true;
}
}

extern "C" Runner *start(const char *file, int threads, const char *path) {
    llama_backend_init();
    Runner *r = new Runner;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    r->model = llama_model_load_from_file(file, mp);
    if (!r->model) { delete r; return nullptr; }
    auto last = std::to_string(llama_model_n_layer(r->model) - 1);
    r->input = "ffn_swiglu-" + last;
    r->residual = "l_out-" + last;
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = capacity;
    cp.kv_unified = true;
    cp.n_seq_max = queries;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.cb_eval = capture;
    cp.cb_eval_user_data = r;
    r->ctx = llama_init_from_model(r->model, cp);
    if (!r->ctx) { delete r; return nullptr; }
    if (path) {
        r->adapter = llama_adapter_lora_init(r->model, path);
        if (!r->adapter || llama_set_adapter_lora(r->ctx, r->adapter, 1.0f)) {
            delete r;
            return nullptr;
        }
    }
    return r;
}
extern "C" void finish(Runner *r) { delete r; }

extern "C" int encode(Runner *r, const char *s, bool bos, int *out) {
    return llama_tokenize(llama_model_get_vocab(r->model), s, strlen(s), out, capacity, bos, true);
}

extern "C" int forward_rhf(Runner *r, int n, const int *tokens, const int *lengths,
                           float *z, int width, float *h, int hidden,
                           const int *ids, int classes, float *scores) {
    if (n < 1 || n > queries) return -1;
    int total = 0;
    for (int i = 0; i <= n; ++i) {
        if (lengths[i] <= 0 || lengths[i] > capacity - total) return -2;
        total += lengths[i];
    }
    llama_memory_clear(llama_get_memory(r->ctx), false);
    auto b = llama_batch_init(total, 0, n);
    for (int part = 0; part <= n; ++part) {
        for (int j = 0; j < lengths[part]; ++j) {
            int k = b.n_tokens++;
            b.token[k] = tokens[k];
            b.pos[k] = j + (part ? lengths[0] : 0);
            b.n_seq_id[k] = part ? 1 : n;
            for (int a = 0; a < b.n_seq_id[k]; ++a) b.seq_id[k][a] = part ? part-1 : a;
            b.logits[k] = part && j == lengths[part]-1;
        }
    }
    r->z.clear();
    r->h.clear();
    int rc = llama_decode(r->ctx, b);
    llama_batch_free(b);
    if (rc || r->z.size() != size_t(n*width) || r->h.size() != size_t(n*hidden)) return -3;
    std::copy(r->z.begin(), r->z.end(), z);
    std::copy(r->h.begin(), r->h.end(), h);
    const auto *logits = llama_get_logits(r->ctx);
    int vocab = llama_vocab_n_tokens(llama_model_get_vocab(r->model));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < classes; ++j) scores[i*classes+j] = logits[i*vocab+ids[j]];
    }
    return total;
}
