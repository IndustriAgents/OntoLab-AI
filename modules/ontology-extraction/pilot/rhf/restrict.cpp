// Reproduce the native Q6_K output kernel on a small subset of vocabulary rows.
#include "ggml-cpu.h"
#include <vector>

extern "C" void restrict_q6(int n, int hidden, int columns, const char *w, const float *x, float *y) {
    auto type = GGML_TYPE_Q6_K;
    const auto *cpu = ggml_get_type_traits_cpu(type);
    const auto *act = ggml_get_type_traits_cpu(cpu->vec_dot_type);
    const auto stride = ggml_row_size(type, hidden);
    std::vector<char> packed(ggml_row_size(cpu->vec_dot_type, hidden));
    for (int i = 0; i < n; ++i) {
        act->from_float(x+i*hidden, packed.data(), hidden);
        for (int j = 0; j < columns; ++j) {
            cpu->vec_dot(hidden, y+i*columns+j, 0, w+j*stride, 0, packed.data(), 0, 1);
        }
    }
}
