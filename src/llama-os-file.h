#pragma once

#include <cstddef>
#include <cstdint>

// The OS layer's read/write file for the KV store (implemented next to the other OS functions, llama-moe-stream.cpp):
// opened for direct I/O where the file system allows it (offsets, lengths and buffers then on llama_os_file_align),
// else buffered. A handle is an fd (Linux / macOS) or a HANDLE (Windows) as an intptr_t; -1 = none.
intptr_t llama_os_file_open_rw(const char * utf8_path, bool & direct);
bool     llama_os_file_pwrite(intptr_t fh, const void * buf, size_t n, uint64_t off);
bool     llama_os_file_pread (intptr_t fh, void * buf, size_t n, uint64_t off);
void     llama_os_file_close (intptr_t fh);
int64_t  llama_os_thread_cpu_us();   // the calling thread's CPU time so far (us; 0 where unknown)
void     llama_os_short_sleep();     // a polling thread's pause between looks: a few microseconds where the system can (Linux:
                                     // a 1 us timer slack for the thread, then a 10 us sleep), else a yield of the time slice
bool     llama_os_file_remove(const char * utf8_path);
