#pragma once
#include <cstdint>

// ---- Wire protocol ----
// Raw little-endian structs. Every request and reply is a MsgHeader followed by
// `length` payload bytes. A connection can carry any number of requests.
//
// LOAD request: the module bytes (PTX, cubin or fatbin)
//      reply:   kernel names, one per line
// RUN  request: RunHeader, kernel name, then for each argument an ArgHeader
//               followed by its bytes (ARG_OUT has none)
//      reply:   contents of the ARG_OUT and ARG_INOUT buffers, in argument order
// A STATUS_ERROR reply carries the error text instead.

#define MAX_PAYLOAD (1ull << 30)  // 1 GiB, per request

enum MsgType { LOAD, RUN };
enum Status { STATUS_OK, STATUS_ERROR };

enum ArgKind {
    ARG_VALUE,  // passed by value, e.g. int N
    ARG_IN,     // pointer to a buffer filled from the request
    ARG_OUT,    // pointer to a zeroed buffer, sent back in the reply
    ARG_INOUT,  // both
};

struct MsgHeader {
    uint64_t type;  // MsgType in requests, Status in replies
    uint64_t length;
};

struct RunHeader {
    uint32_t grid[3];   // number of blocks
    uint32_t block[3];  // threads per block
    uint32_t nameLength;
    uint32_t argCount;
};

struct ArgHeader {
    uint64_t kind;  // ArgKind
    uint64_t size;  // bytes: of the value itself, or of the buffer
};
