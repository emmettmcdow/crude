// Example: runs vector_add on a remote GPU.
//
//   g++ -std=c++17 -Wall client.cpp rcuda_client.cpp -o client
//   ./client [host]
#include <cstdio>
#include <string>
#include <vector>

#include "rcuda_client.hpp"

int main(int argc, char **argv) {
  try {
    rcuda::Client gpu(argc > 1 ? argv[1] : "localhost");
    std::string kernel = gpu.loadFile("rcuda.ptx").at(0);
    printf("loaded %s\n", kernel.c_str());

    int n = 1000;
    std::vector<float> a(n), b(n), c(n);
    for (int i = 0; i < n; i++) { a[i] = i; b[i] = 2 * i; }

    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    gpu.run(kernel, blocks, threads,
            {rcuda::in(a), rcuda::in(b), rcuda::out(c), rcuda::value(n)});

    printf("%g + %g = %g\n", a[n - 1], b[n - 1], c[n - 1]);
  } catch (const std::exception& e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return 0;
}
