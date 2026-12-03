/* Gate only. Neither release ELF prints all six parsed dimensions. Observe
 * std::stoi's real glibc conversion while Workload::initialize_workload is
 * active, without rebuilding/replacing the known analytical executable.
 * HEADER_PROBE_RANGE is the nm -S range in its containing ELF, before ASLR.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <execinfo.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static long (*next_strtol)(const char *, char **, int);
static const char *module;
static unsigned long lo, hi;

__attribute__((constructor)) static void probe_init(void) {
    next_strtol = dlsym(RTLD_NEXT, "__isoc23_strtol");
    module = getenv("HEADER_PROBE_MODULE");
    const char *range = getenv("HEADER_PROBE_RANGE");
    if (!next_strtol || !range || sscanf(range, "%lx:%lx", &lo, &hi) != 2) abort();
}

long __isoc23_strtol(const char *s, char **end, int base) {
    if (!next_strtol) next_strtol = dlsym(RTLD_NEXT, "__isoc23_strtol");
    long v = next_strtol(s, end, base);
    int saved = errno;
    if (module) {
        void *frames[24];
        int n = backtrace(frames, 24);
        for (int i = 1; i < n; ++i) {
            Dl_info info;
            if (!dladdr(frames[i], &info)) continue;
            uintptr_t pc = (uintptr_t)frames[i] - (uintptr_t)info.dli_fbase;
            if (pc < lo || pc >= hi) continue;
            const char *base_name = strrchr(info.dli_fname, '/');
            if (!strcmp(base_name ? base_name+1 : info.dli_fname, module)) {
                fprintf(stderr, "header_probe module=%s pc=%lx value=%ld\n", module, (unsigned long)pc, v);
                break;
            }
        }
    }
    errno = saved;
    return v;
}
