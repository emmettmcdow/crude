// Client library for the rcuda server: load kernels onto a remote GPU and run
// them. Needs no CUDA on the client machine.
//
//   rcuda::Client gpu("localhost");
//   std::string kernel = gpu.loadFile("rcuda.ptx").at(0);
//   gpu.run(kernel, blocks, threads,
//           {rcuda::in(a), rcuda::in(b), rcuda::out(c), rcuda::value(n)});
//
// Build by compiling rcuda_client.cpp into your program.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace rcuda {

// The server refused a request (bad PTX, wrong args, ...). The connection is
// still usable.
struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// The connection failed. Make a new Client to continue.
struct ConnectionError : Error {
  using Error::Error;
};

// Like CUDA's dim3: converts from a plain number, e.g. 256 means {256, 1, 1}.
struct Dim3 {
  uint32_t x, y, z;
  Dim3(uint32_t x, uint32_t y = 1, uint32_t z = 1) : x(x), y(y), z(z) {}
};

// One kernel argument. Make these with value(), in(), out() and inout() below.
// Buffers are referenced, not copied, so they must outlive the run() call.
struct Arg {
  std::vector<char> value;     // by-value arguments only
  const void* send = nullptr;  // buffer to upload, if any
  void* receive = nullptr;     // buffer to download into, if any
  size_t size = 0;             // bytes
};

// Passed by value. The type must match the kernel's parameter exactly: the
// server can detect a wrong size, but not a float passed as an int.
template <typename T> Arg value(const T& v) {
  static_assert(std::is_trivially_copyable<T>::value, "kernel arguments must be plain data");
  static_assert(!std::is_pointer<T>::value && !std::is_array<T>::value,
                "client pointers mean nothing on the GPU: use in(), out() or inout()");
  const char* p = reinterpret_cast<const char*>(&v);
  Arg arg;
  arg.value.assign(p, p + sizeof(T));
  arg.size = sizeof(T);
  return arg;
}

// A buffer the kernel reads.
template <typename T> Arg in(const T* data, size_t count) {
  static_assert(std::is_trivially_copyable<T>::value, "buffers must hold plain data");
  Arg arg;
  arg.send = data;
  arg.size = count * sizeof(T);
  return arg;
}

// A buffer the kernel writes. Starts zeroed on the GPU.
template <typename T> Arg out(T* data, size_t count) {
  static_assert(std::is_trivially_copyable<T>::value, "buffers must hold plain data");
  Arg arg;
  arg.receive = data;
  arg.size = count * sizeof(T);
  return arg;
}

// A buffer the kernel reads and writes.
template <typename T> Arg inout(T* data, size_t count) {
  Arg arg = out(data, count);
  arg.send = data;
  return arg;
}

// Vector versions. out() fills the vector at its current size, so size it first.
template <typename T> Arg in(const std::vector<T>& v) { return in(v.data(), v.size()); }
template <typename T> Arg out(std::vector<T>& v) { return out(v.data(), v.size()); }
template <typename T> Arg inout(std::vector<T>& v) { return inout(v.data(), v.size()); }

// A connection to the server. Not thread-safe. The server handles one
// connection at a time, so other clients wait until this is destroyed.
class Client {
 public:
  explicit Client(const std::string& host, uint16_t port = 6969);
  ~Client();
  Client(const Client&) = delete;
  Client& operator=(const Client&) = delete;

  // Loads a PTX, cubin or fatbin module and returns the names of its kernels.
  // They stay loaded on the server after this client disconnects.
  std::vector<std::string> load(const void* module, size_t size);
  std::vector<std::string> loadFile(const std::string& path);

  // Runs a loaded kernel and waits for it, filling the out() and inout()
  // buffers. They are left untouched if the server returns an Error.
  void run(const std::string& kernel, Dim3 blocks, Dim3 threadsPerBlock,
           const std::vector<Arg>& args);

 private:
  int fd = -1;

  void sendAll(const void* data, size_t size);
  void readAll(void* data, size_t size);
  void sendHeader(uint64_t type, uint64_t length);
  uint64_t readReply();
  [[noreturn]] void disconnect(const std::string& why);
};

}  // namespace rcuda
