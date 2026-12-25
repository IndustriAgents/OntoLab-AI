#!/bin/sh
set -eu
src=${1:?pass llama.cpp source path}
lib="$src/build/bin"
cmake -S "$src" -B "$src/build" -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$src/build" --target llama -j 12
c++ -std=c++17 -O3 -shared -fPIC -I"$src/include" -I"$src/ggml/include" bridge.cpp -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml-base -o "$lib/bridge.so"
c++ -std=c++17 -O3 -shared -fPIC -I"$src/ggml/include" restrict.cpp -L"$lib" -Wl,-rpath,"$lib" -lggml-cpu -lggml-base -o "$lib/restrict.so"
