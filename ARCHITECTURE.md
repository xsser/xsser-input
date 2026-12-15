# xsser输入法 — 系统架构与零出网本地安全技术说明

## 1. 设计准则：物理级 100% 离线与零信任边界

`xsser输入法`（Bundle ID: `com.xsser.inputmethod`）从底层架构上杜绝任何语音、文本或屏幕上下文离开本机：

- **零云端 API 与零遥测**：不依赖任何第三方云端 ASR 或公网大模型接口，无需 API Key，无任何埋点、崩溃上报或后台外连线程。
- **音频仅驻留进程内存**：`app/libnative_audio.dylib` 基于 macOS 原生 `AudioQueue` 在环形内存缓冲区内完成 16kHz 单声道 PCM 采样与实时流式读取（`peek_samples`），转写完成后立即覆写释放，不在磁盘写入录音临时文件。
- **同进程原生启动器绑定 TCC 权限**：`launcher/main.c` 编译为 Universal 2（`arm64` + `x86_64`）原生 Mach-O 可执行文件 `XsserInput`，在同进程内通过 `dlopen(libpython3.11.dylib)` 启动嵌入式 Python 3.11 运行时，确保 macOS 麦克风、辅助功能与输入监控权限严格收敛绑定于 `xsser输入法.app` 本体。
- **本地回环严格隔离**：Intel `x86_64` 模式下的 GGUF 纠错子进程固定绑定 `127.0.0.1` 随机空闲端口，并在客户端显式绕过全部系统代理（`ProxyHandler({})`），随主进程退出自动销毁。

## 2. 跨芯片双后端自适应架构

| 模块层 | Apple Silicon (`arm64` M1–M5) | Intel Mac (`x86_64`) |
|---|---|---|
| 原生启动器 | `XsserInput` (Universal 2 Mach-O) | `XsserInput` (Universal 2 Mach-O) |
| 音频采集引擎 | `libnative_audio.dylib` (Universal 2 `AudioQueue`) | `libnative_audio.dylib` (Universal 2 `AudioQueue`) |
| Stage 1 声学识别 | `Qwen3-ASR-1.7B-bf16` (MLX Metal GPU + 前缀树束搜索) | `Qwen3-ASR-0.6B-int8` (`sherpa-onnx` CPU INT8) |
| Stage 2 全文纠错 | `Qwen3.5-4B-4bit` (MLX GPU + 静态 Prefix Cache) | `Qwen3.5-4B-Q4_K_M.gguf` (`llama-server` 单槽位缓存) |
| 可选扩展模型 | `Qwen3.5` (`0.8B`/`2B`/`4B`/`9B`), `Qwen3.6-27B`, `Qwen3.8-27B` | 内置离线开箱即用 |

## 3. 核心源码目录结构

- `launcher/`：Universal 2 C 原生启动器，负责架构探测、环境变量隔离与同进程拉起嵌入式 Python。
- `app/runtime_paths.py`：跨架构路径解析、硬件内存探测、可选模型目录与词库无损升级合并。
- `app/native_audio.c` / `app/native_audio.py`：低延迟 `AudioQueue` 采集、实时电平计算与非阻塞音频快照读取。
- `app/asr_pipeline.py`：实时流式分段快解（超 12s 能量波谷前缀锁定）、第一阶段初稿生成与第二阶段四维全文纠错。
- `app/onnx_gguf_backend.py`：Intel `x86_64` 与通用 CPU 离线推理后端。
- `app/security_terms.py`：网络安全与红蓝对抗复合词合并（`Pentest`、`CyberStrike`、`Burp Suite`、`CodeQL` 等）及中英切换气口误断句号修复。
- `app/context_provider.py` / `app/phonetic_matcher.py`：活跃窗口 `<8ms` 可见英文专有词动态发现、跨语种音素检索与防幻觉音素守卫。
- `app/text_injector.py`：GUI 输入框智能双段式原地无感替换（AX 原子替换 + UTF-16 选区回退）与终端应用一次性终稿注入。
- `app/ui_hud.py` / `app/settings_window.py`：零抢焦点实时流式悬浮胶囊与原生 PyObjC AppKit 五页可视化设置中心（支持全键盘任意单键/功能键/组合键录制与双触发模式）。
- `app/voice_input.py` / `app/voice_cli.py`：后台单实例守护进程、全局 `CGEventTap` 状态机与终端 `voice` 命令行控制工具。
- `packaging/`：双架构独立 Python 3.11 运行时构建、离线模型打包、深度代码签名与 `.pkg` / `.dmg` 自动化构建流水线。
