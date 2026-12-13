#include "rcuda_client.hpp"

#include <cerrno>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>

#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include "rcuda.hpp"

namespace rcuda {

static ArgKind kindOf(const Arg& arg) {
  if (arg.send && arg.receive) return ARG_INOUT;
  if (arg.send) return ARG_IN;
  if (arg.receive) return ARG_OUT;
  return ARG_VALUE;
}

Client::Client(const std::string& host, uint16_t port) {
  addrinfo hints = {};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo* found;
  std::string where = host + ":" + std::to_string(port);
  int err = getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &found);
  if (err) throw ConnectionError("cannot resolve " + where + ": " + gai_strerror(err));

  // "localhost" can resolve to both IPv6 and IPv4; take whichever answers.
  int lastError = 0;
  for (addrinfo* a = found; a && fd < 0; a = a->ai_next) {
    fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
    if (fd >= 0 && connect(fd, a->ai_addr, a->ai_addrlen) == 0) break;
    lastError = errno;
    if (fd >= 0) close(fd);
    fd = -1;
  }
  freeaddrinfo(found);
  if (fd < 0) throw ConnectionError("cannot connect to " + where + ": " + strerror(lastError));

  // Send small pieces right away instead of waiting to batch them.
  int yes = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
}

Client::~Client() {
  if (fd >= 0) close(fd);
}

// After an I/O error we no longer know where the next message starts, so the
// connection can't be reused.
void Client::disconnect(const std::string& why) {
  if (fd >= 0) close(fd);
  fd = -1;
  throw ConnectionError(why);
}

void Client::sendAll(const void* data, size_t size) {
  const char* p = static_cast<const char*>(data);
  while (size > 0) {
    ssize_t sent = send(fd, p, size, MSG_NOSIGNAL);
    if (sent < 0 && errno == EINTR) continue;
    if (sent <= 0) disconnect(std::string("send failed: ") + strerror(errno));
    p += sent;
    size -= sent;
  }
}

void Client::readAll(void* data, size_t size) {
  char* p = static_cast<char*>(data);
  while (size > 0) {
    ssize_t got = recv(fd, p, size, 0);
    if (got < 0 && errno == EINTR) continue;
    if (got < 0) disconnect(std::string("receive failed: ") + strerror(errno));
    if (got == 0) disconnect("server closed the connection");
    p += got;
    size -= got;
  }
}

void Client::sendHeader(uint64_t type, uint64_t length) {
  if (fd < 0) throw ConnectionError("not connected");
  // The server hangs up on oversized requests, so catch them before sending.
  if (length > MAX_PAYLOAD)
    throw Error("request is " + std::to_string(length) + " bytes, the limit is " +
                std::to_string(MAX_PAYLOAD));
  MsgHeader header{type, length};
  sendAll(&header, sizeof(header));
}

// Returns the size of the payload that follows, or throws the server's error.
uint64_t Client::readReply() {
  MsgHeader header;
  readAll(&header, sizeof(header));
  if (header.type == STATUS_OK) return header.length;
  if (header.type != STATUS_ERROR || header.length > MAX_PAYLOAD)
    disconnect("unexpected reply: is this an rcuda server?");
  std::string message(header.length, '\0');
  readAll(&message[0], message.size());
  throw Error(message);
}

std::vector<std::string> Client::load(const void* module, size_t size) {
  sendHeader(LOAD, size);
  sendAll(module, size);

  uint64_t length = readReply();
  if (length > MAX_PAYLOAD) disconnect("unexpected reply: is this an rcuda server?");
  std::string text(length, '\0');
  readAll(&text[0], text.size());

  std::vector<std::string> names;
  std::istringstream lines(text);
  for (std::string name; std::getline(lines, name);) names.push_back(name);
  return names;
}

std::vector<std::string> Client::loadFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw Error("cannot open " + path);
  std::vector<char> module{std::istreambuf_iterator<char>(f), {}};
  return load(module.data(), module.size());
}

void Client::run(const std::string& kernel, Dim3 blocks, Dim3 threads,
                 const std::vector<Arg>& args) {
  uint64_t length = sizeof(RunHeader) + kernel.size();
  uint64_t expected = 0;
  for (const Arg& arg : args) {
    length += sizeof(ArgHeader);
    if (kindOf(arg) != ARG_OUT) length += arg.size;
    if (arg.receive) expected += arg.size;
  }

  sendHeader(RUN, length);
  RunHeader header{{blocks.x, blocks.y, blocks.z},
                   {threads.x, threads.y, threads.z},
                   static_cast<uint32_t>(kernel.size()),
                   static_cast<uint32_t>(args.size())};
  sendAll(&header, sizeof(header));
  sendAll(kernel.data(), kernel.size());
  for (const Arg& arg : args) {
    ArgHeader argHeader{kindOf(arg), arg.size};
    sendAll(&argHeader, sizeof(argHeader));
    if (argHeader.kind == ARG_VALUE) sendAll(arg.value.data(), arg.size);
    else if (arg.send) sendAll(arg.send, arg.size);
  }

  if (readReply() != expected) disconnect("server returned the wrong amount of data");
  for (const Arg& arg : args)
    if (arg.receive) readAll(arg.receive, arg.size);
}

}  // namespace rcuda
