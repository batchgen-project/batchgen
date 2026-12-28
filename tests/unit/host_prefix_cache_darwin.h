// Force-include only for standalone Darwin tests. Use an unlinked file
// instead of memfd and a process-shared mutex without owner-death recovery.
#ifdef __APPLE__
#include <cstdlib>
#include <fcntl.h>
#include <pthread.h>
#include <sys/syscall.h>
#include <unistd.h>

inline int PrefixTestFile() {
    char path[] = "/tmp/batchgen-prefix-XXXXXX";
    int fd = mkstemp(path);
    if (fd >= 0) {
        unlink(path);
    }
    return fd;
}
#define syscall(number, name, flags) PrefixTestFile()
#define pthread_mutexattr_setrobust(attr, mode) 0
#endif
