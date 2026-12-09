// Windows HIP app-local amdhip64_7.dll delay-load hook (Iter 11a, ZERO System32/registry edits).
// Activated ONLY when STRATA_APPLOCAL_HIP=1 is set in the environment; otherwise returns nullptr
// so Windows resolves amdhip64_7.dll identically to stock builds.
#if defined(_WIN32)
#include <windows.h>
#include <delayimp.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static FARPROC WINAPI strata_applocal_hip_dli_hook(unsigned dliNotify, PDelayLoadInfo pdli) {
    if (dliNotify == dliNotePreLoadLibrary && pdli != nullptr && pdli->szDll != nullptr &&
        _stricmp(pdli->szDll, "amdhip64_7.dll") == 0) {
        const char* env = std::getenv("STRATA_APPLOCAL_HIP");
        if (env != nullptr && env[0] == '1') {
            char exe[MAX_PATH * 2] = {};
            const DWORD n = GetModuleFileNameA(nullptr, exe, (DWORD) sizeof(exe));
            if (n > 0 && n < sizeof(exe)) {
                char* slash = std::strrchr(exe, '\\');
                if (slash == nullptr) slash = std::strrchr(exe, '/');
                if (slash != nullptr) {
                    slash[1] = '\0';
                    char kpack[MAX_PATH * 2] = {};
                    std::snprintf(kpack, sizeof(kpack), "%srocm_kpack.dll", exe);
                    if (GetFileAttributesA(kpack) != INVALID_FILE_ATTRIBUTES) {
                        (void) LoadLibraryExA(kpack, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
                    }
                    char dll[MAX_PATH * 2] = {};
                    std::snprintf(dll, sizeof(dll), "%samdhip64_7.dll", exe);
                    if (GetFileAttributesA(dll) != INVALID_FILE_ATTRIBUTES) {
                        HMODULE h = LoadLibraryExA(dll, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
                        if (h != nullptr) {
                            return reinterpret_cast<FARPROC>(h);
                        }
                        std::fprintf(stderr, "strata applocal_hip: LoadLibraryExA(%s) failed (err=%lu)\n",
                                     dll, (unsigned long) GetLastError());
                    }
                }
            }
        }
    }
    return nullptr;
}

extern "C" const PfnDliHook __pfnDliNotifyHook2 = strata_applocal_hip_dli_hook;
#endif
