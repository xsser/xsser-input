/*
 * 千问语音输入 (QwenVoiceInput) — macOS Universal 2 (arm64 + x86_64) 原生同进程宿主启动器
 *
 * 核心设计（解决 macOS TCC 权限归属）：
 * - 严禁 execve 外部 python3 二进制，避免麦克风 / 辅助功能 / 输入监控权限漂移到 python3；
 * - 在本 Mach-O 进程内通过 dlopen(..., RTLD_LAZY | RTLD_GLOBAL) 加载当前架构专属的
 *   Contents/Resources/runtime/<arch>/python/lib/libpython3.11.dylib，并直接调用 Py_BytesMain；
 * - 使 macOS 系统的 TCC 权限记录、菜单栏进程标识、NSBundle.mainBundle() 与应用图标
 *   100% 绑定到 /Applications/千问语音输入.app/Contents/MacOS/QwenVoiceInput。
 *
 * 命令行调度：
 * - 默认模式：执行 <Resources>/app/voice_input.py 并透传所有参数（自动过滤 macOS -psn_*）
 * - --cli 模式：执行 <Resources>/app/voice_cli.py 并透传后续参数（供 /usr/local/bin/voice 调用）
 * - --python 模式：直接将后续参数交给内置 Py_BytesMain（供进程内自检/测试使用）
 * - --launcher-info：打印架构与路径解析诊断 JSON 后直接退出 0
 */

#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__) || defined(__arm64__)
static const char *const kArchName = "arm64";
#elif defined(__x86_64__)
static const char *const kArchName = "x86_64";
#else
#error "Unsupported macOS CPU architecture: expected arm64 or x86_64"
#endif

typedef int (*Py_BytesMain_t)(int argc, char **argv);

static bool path_is_dir(const char *path) {
    struct stat st;
    return (path != NULL && stat(path, &st) == 0 && S_ISDIR(st.st_mode));
}

static bool path_is_file(const char *path) {
    struct stat st;
    return (path != NULL && stat(path, &st) == 0 && S_ISREG(st.st_mode));
}

static bool resolve_executable_path(char *out, size_t out_size) {
    uint32_t raw_size = 0;
    (void)_NSGetExecutablePath(NULL, &raw_size);
    if (raw_size == 0) {
        raw_size = PATH_MAX * 2;
    }

    char *raw_buf = (char *)malloc((size_t)raw_size + 1);
    if (raw_buf == NULL) {
        return false;
    }

    if (_NSGetExecutablePath(raw_buf, &raw_size) != 0) {
        free(raw_buf);
        return false;
    }

    char resolved[PATH_MAX];
    if (realpath(raw_buf, resolved) == NULL) {
        free(raw_buf);
        return false;
    }
    free(raw_buf);

    size_t len = strlen(resolved);
    if (len == 0 || len >= out_size) {
        return false;
    }
    memcpy(out, resolved, len + 1);
    return true;
}

static bool strip_last_component(char *path) {
    size_t len = strlen(path);
    while (len > 1 && path[len - 1] == '/') {
        path[--len] = '\0';
    }
    char *slash = strrchr(path, '/');
    if (slash == NULL) {
        return false;
    }
    if (slash == path) {
        path[1] = '\0';
    } else {
        *slash = '\0';
    }
    return true;
}

static bool join_path(char *dst, size_t dst_size, const char *base, const char *rel) {
    int n = snprintf(dst, dst_size, "%s/%s", base, rel);
    return (n > 0 && (size_t)n < dst_size);
}

static bool resolve_bundle_resources(const char *resolved_exe, char *out, size_t out_size) {
    /* 1. 标准 .app 结构：<App>.app/Contents/MacOS/QwenVoiceInput -> <App>.app/Contents/Resources */
    char base[PATH_MAX];
    if (strlen(resolved_exe) < sizeof(base)) {
        strcpy(base, resolved_exe);
        if (strip_last_component(base) && strip_last_component(base)) {
            char cand[PATH_MAX];
            if (join_path(cand, sizeof(cand), base, "Resources") && path_is_dir(cand)) {
                char real_res[PATH_MAX];
                const char *final_res = realpath(cand, real_res) ? real_res : cand;
                if (strlen(final_res) < out_size) {
                    strcpy(out, final_res);
                    return true;
                }
            }
        }
    }

    /* 2. 开发/测试态显式环境变量回退（仅当标准 Contents/Resources 不存在时） */
    const char *env_res = getenv("XSSER_INPUT_BUNDLE_RESOURCES");
    if (env_res == NULL || env_res[0] == '\0') {
        env_res = getenv("QWEN_VOICE_BUNDLE_RESOURCES");
    }
    if (env_res != NULL && env_res[0] != '\0' && path_is_dir(env_res)) {
        char real_res[PATH_MAX];
        const char *final_res = realpath(env_res, real_res) ? real_res : env_res;
        if (strlen(final_res) < out_size) {
            strcpy(out, final_res);
            return true;
        }
    }

    return false;
}

static void print_json_escaped(const char *s) {
    putchar('"');
    for (const unsigned char *p = (const unsigned char *)s; *p != '\0'; ++p) {
        switch (*p) {
            case '"':  fputs("\\\"", stdout); break;
            case '\\': fputs("\\\\", stdout); break;
            case '\n': fputs("\\n", stdout); break;
            case '\r': fputs("\\r", stdout); break;
            case '\t': fputs("\\t", stdout); break;
            default:
                if (*p < 0x20) {
                    printf("\\u%04x", (unsigned int)*p);
                } else {
                    putchar(*p);
                }
                break;
        }
    }
    putchar('"');
}

int main(int argc, char **argv) {
    char resolved_exe[PATH_MAX] = {0};
    if (!resolve_executable_path(resolved_exe, sizeof(resolved_exe))) {
        fprintf(stderr, "[QwenVoiceInput] 无法解析当前可执行文件路径: %s\n", strerror(errno));
        return 2;
    }

    char resources_dir[PATH_MAX] = {0};
    bool has_resources = resolve_bundle_resources(resolved_exe, resources_dir, sizeof(resources_dir));

    /* 过滤 macOS LaunchServices 可能注入的 -psn_* 参数 */
    int clean_cap = argc + 4;
    char **clean_args = (char **)calloc((size_t)clean_cap, sizeof(char *));
    if (clean_args == NULL) {
        fprintf(stderr, "[QwenVoiceInput] 内存分配失败\n");
        return 2;
    }
    int clean_count = 0;
    for (int i = 1; i < argc; ++i) {
        if (argv[i] != NULL && strncmp(argv[i], "-psn_", 5) == 0) {
            continue;
        }
        clean_args[clean_count++] = argv[i];
    }

    char python_home[PATH_MAX] = {0};
    char libpython_path[PATH_MAX] = {0};
    char python_bin_path[PATH_MAX] = {0};
    char app_dir[PATH_MAX] = {0};
    char models_dir[PATH_MAX] = {0};
    char certifi_pem[PATH_MAX] = {0};

    if (has_resources) {
        char runtime_rel[128];
        snprintf(runtime_rel, sizeof(runtime_rel), "runtime/%s/python", kArchName);

        if (!join_path(python_home, sizeof(python_home), resources_dir, runtime_rel) ||
            !join_path(libpython_path, sizeof(libpython_path), python_home, "lib/libpython3.11.dylib") ||
            !join_path(python_bin_path, sizeof(python_bin_path), python_home, "bin/python3") ||
            !join_path(app_dir, sizeof(app_dir), resources_dir, "app") ||
            !join_path(models_dir, sizeof(models_dir), resources_dir, "models") ||
            !join_path(certifi_pem, sizeof(certifi_pem), python_home, "lib/python3.11/site-packages/certifi/cacert.pem")) {
            fprintf(stderr, "[QwenVoiceInput] 应用资源路径超出系统长度限制\n");
            free(clean_args);
            return 2;
        }
    }

    /* 诊断模式：用于构建期双架构 (arm64 + x86_64) 启动自检 */
    if (clean_count >= 1 && strcmp(clean_args[0], "--launcher-info") == 0) {
        fputs("{\"arch\":", stdout);
        print_json_escaped(kArchName);
        fputs(",\"pid\":", stdout);
        printf("%d", (int)getpid());
        fputs(",\"executable\":", stdout);
        print_json_escaped(resolved_exe);
        fputs(",\"resources_found\":", stdout);
        fputs(has_resources ? "true" : "false", stdout);
        fputs(",\"resources_dir\":", stdout);
        print_json_escaped(resources_dir);
        fputs(",\"python_home\":", stdout);
        print_json_escaped(python_home);
        fputs(",\"libpython_path\":", stdout);
        print_json_escaped(libpython_path);
        fputs(",\"libpython_exists\":", stdout);
        fputs(path_is_file(libpython_path) ? "true" : "false", stdout);
        fputs(",\"app_dir\":", stdout);
        print_json_escaped(app_dir);
        fputs("}\n", stdout);
        free(clean_args);
        return 0;
    }

    if (!has_resources) {
        fprintf(stderr,
                "[QwenVoiceInput] 未找到应用资源目录 (Contents/Resources)，当前二进制: %s\n",
                resolved_exe);
        free(clean_args);
        return 2;
    }

    if (!path_is_file(libpython_path)) {
        fprintf(stderr,
                "[QwenVoiceInput] 未找到 %s 架构的内置 Python 动态库: %s\n",
                kArchName, libpython_path);
        free(clean_args);
        return 2;
    }

    /* 清理可能来自外部终端虚拟环境的干扰变量 */
    unsetenv("PYTHONSTARTUP");
    unsetenv("PYTHONCASEOK");
    unsetenv("PYTHONINSPECT");
    unsetenv("PYTHONEXECUTABLE");
    unsetenv("VIRTUAL_ENV");
    unsetenv("CONDA_PREFIX");

    /* 注入隔离且跨架构自包含的运行时环境变量 */
    setenv("PYTHONHOME", python_home, 1);
    setenv("PYTHONPATH", app_dir, 1);
    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("PYTHONDONTWRITEBYTECODE", "1", 1);
    setenv("PYTHONUNBUFFERED", "1", 1);
    setenv("PYTHONUTF8", "1", 1);
    setenv("XSSER_INPUT_BUNDLE_RESOURCES", resources_dir, 1);
    setenv("XSSER_INPUT_MODELS_DIR", models_dir, 1);
    setenv("QWEN_VOICE_BUNDLE_RESOURCES", resources_dir, 1);
    setenv("QWEN_VOICE_MODELS_DIR", models_dir, 1);
    setenv("QWEN_VOICE_ARCH", kArchName, 1);
    setenv("QWEN_VOICE_EXECUTABLE", resolved_exe, 1);
    setenv("LANG", "en_US.UTF-8", 1);
    setenv("LC_CTYPE", "en_US.UTF-8", 1);

    const char *cur_cert = getenv("SSL_CERT_FILE");
    if ((cur_cert == NULL || cur_cert[0] == '\0') && path_is_file(certifi_pem)) {
        setenv("SSL_CERT_FILE", certifi_pem, 1);
    }

    const char *cur_path = getenv("PATH");
    if (cur_path == NULL || cur_path[0] == '\0') {
        setenv("PATH", "/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin", 1);
    }

    /* 构造传给 Py_BytesMain 的参数数组 */
    char script_path[PATH_MAX] = {0};
    bool passthrough_python = false;
    int forward_start = 0;

    if (clean_count >= 1 && strcmp(clean_args[0], "--cli") == 0) {
        if (!join_path(script_path, sizeof(script_path), app_dir, "voice_cli.py")) {
            fprintf(stderr, "[QwenVoiceInput] voice_cli.py 路径过长\n");
            free(clean_args);
            return 2;
        }
        forward_start = 1;
    } else if (clean_count >= 1 && strcmp(clean_args[0], "--python") == 0) {
        passthrough_python = true;
        forward_start = 1;
    } else {
        if (!join_path(script_path, sizeof(script_path), app_dir, "voice_input.py")) {
            fprintf(stderr, "[QwenVoiceInput] voice_input.py 路径过长\n");
            free(clean_args);
            return 2;
        }
        forward_start = 0;
    }

    if (!passthrough_python && !path_is_file(script_path)) {
        fprintf(stderr, "[QwenVoiceInput] 未找到入口脚本: %s\n", script_path);
        free(clean_args);
        return 2;
    }

    /*
     * py_argv[0] 优先指向同架构内置 python3 路径：
     * - macOS TCC 与 NSBundle.mainBundle() 读取内核主进程 Mach-O（始终为 QwenVoiceInput）；
     * - Python 内部 sys.executable 指向内置 python3，确保子进程（如后台个人微调或
     *   multiprocessing resource_tracker）可直接以纯净 Python 解释器启动。
     */
    char *prog_argv0 = (access(python_bin_path, X_OK) == 0) ? python_bin_path : resolved_exe;

    int py_argc = 0;
    int max_py_argc = clean_count + 3;
    char **py_argv = (char **)calloc((size_t)max_py_argc + 1, sizeof(char *));
    if (py_argv == NULL) {
        fprintf(stderr, "[QwenVoiceInput] 参数数组内存分配失败\n");
        free(clean_args);
        return 2;
    }

    py_argv[py_argc++] = prog_argv0;
    if (!passthrough_python) {
        py_argv[py_argc++] = script_path;
    }
    for (int i = forward_start; i < clean_count; ++i) {
        py_argv[py_argc++] = clean_args[i];
    }
    py_argv[py_argc] = NULL;

    /* 同进程动态加载 libpython3.11.dylib（RTLD_GLOBAL 供全部 C 扩展 .so 共享符号） */
    dlerror();
    void *py_handle = dlopen(libpython_path, RTLD_LAZY | RTLD_GLOBAL);
    if (py_handle == NULL) {
        const char *err = dlerror();
        fprintf(stderr,
                "[QwenVoiceInput] 加载 libpython3.11.dylib 失败 (%s): %s\n",
                libpython_path, err ? err : "unknown error");
        free(py_argv);
        free(clean_args);
        return 127;
    }

    dlerror();
    void *sym = dlsym(py_handle, "Py_BytesMain");
    const char *sym_err = dlerror();
    if (sym == NULL || sym_err != NULL) {
        fprintf(stderr,
                "[QwenVoiceInput] 解析符号 Py_BytesMain 失败: %s\n",
                sym_err ? sym_err : "symbol not found");
        dlclose(py_handle);
        free(py_argv);
        free(clean_args);
        return 127;
    }

    Py_BytesMain_t py_bytes_main = (Py_BytesMain_t)sym;
    int rc = py_bytes_main(py_argc, py_argv);

    free(py_argv);
    free(clean_args);
    return rc;
}
