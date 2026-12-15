<div align="center">

<img src="docs/assets/logo-512.png" alt="xsser输入法 Logo" width="136" height="136" />

# xsser输入法 (xsser-input)

**100% 纯本地离线 · 零出网隐私级 macOS 智能语音输入法**  
*Air-Gapped, Zero-Telemetry Local AI Voice Input Method for Apple Silicon & Intel Macs*

[![Release](https://img.shields.io/github/v/release/xsser/xsser-input?style=flat-square&color=10b981&label=Release)](https://github.com/xsser/xsser-input/releases)
[![Platform](https://img.shields.io/badge/macOS-12.0%2B%20Universal%202-0ea5e9?style=flat-square&logo=apple&logoColor=white)](https://github.com/xsser/xsser-input/releases)
[![Arch](https://img.shields.io/badge/Arch-Apple%20Silicon%20%26%20Intel-6366f1?style=flat-square)](ARCHITECTURE.md)
[![Privacy](https://img.shields.io/badge/Privacy-100%25%20Offline%20%C2%B7%20Zero%20Egress-059669?style=flat-square)](#%EF%B8%8F-安全与隐私架构物理级-100-离线承诺)
[![Engine](https://img.shields.io/badge/Models-Qwen3--ASR%20%2B%20Qwen3.5-8b5cf6?style=flat-square)](#-多档本地模型矩阵)
[![License](https://img.shields.io/badge/License-MIT-f59e0b?style=flat-square)](LICENSE)

[**立即下载安装包**](https://github.com/xsser/xsser-input/releases/latest) · [**离线安全承诺**](#%EF%B8%8F-安全与隐私架构物理级-100-离线承诺) · [**界面预览**](#-原生界面实拍预览) · [**核心特性**](#-核心特性) · [**性能基准**](#-跨芯片性能与内存实测) · [**从源码构建**](#-从源码构建通用安装包)

</div>

---

## 🛡️ 安全与隐私架构：物理级 100% 离线承诺

常规商业语音输入法需要将你的**麦克风原始录音、当前输入框文本与上下文词库**实时上传至云端服务器处理。在**红蓝对抗演练、漏洞研究（0-day / PoC 讨论）、企业核心源码审计、私钥架构沟通及高敏个人隐私**场景下，云端语音转写意味着不可控的数据外泄暴露面。

**`xsser输入法` 为零信任高安全场景而生 —— 你的声音与屏幕文字，1 字节都不会离开本机：**

| 安全维度 | `xsser输入法` 架构实现 | 传统云端语音输入法 |
| :--- | :--- | :--- |
| **模型推理位置** | **100% 本机离线运行**（Apple Metal GPU / 本地 CPU），拔掉网线、关闭 Wi-Fi 满速可用 | 强依赖公网云端集群，断网即不可用 |
| **云端请求与 API Key** | **零云端调用、零账号登录、零 API Key** | 需绑定账号或传输音频流至第三方 API |
| **麦克风音频生命周期** | 原生 `AudioQueue` C 动态库**仅在进程私有环形内存中采样**，转写结束立即覆写释放，**零磁盘 `.wav` 录音文件残留** | 音频经网络传输并可能留存于服务端日志或训练池 |
| **遥测与后台外连** | **零遥测 SDK、零埋点、零崩溃上报**；本地 GGUF 引擎仅绑定 `127.0.0.1` 回环并显式剥离一切系统代理 | 普遍内置行为统计与云端热词同步 |
| **屏幕上下文识词** | 仅通过 macOS 本地 Accessibility API 在本机内存 `< 8ms` 瞬时提取可见英文词汇，**随用随焚，绝不外传** | 上下文摘要可能随纠错请求上传云端 |
| **可审计性** | **100% MIT 全源码公开**，支持任意防火墙（Little Snitch / LuLu / Wireshark）断网实测 | 闭源黑盒，无法审计真实上传负载 |

> [!TIP]
> **三步独立验证零出网（Zero-Egress Verification）**
> 1. 在 macOS 上开启 **LuLu** 或 **Little Snitch** 网络监控（或直接**关闭 Wi-Fi / 拔掉网线**）；
> 2. 双击安装运行 `xsser输入法.app`（使用全离线完整版安装包）；
> 3. 进行任意中英混输语音识别与全文纠错 —— 外部出站网络连接数恒为 **`0`**。

---

## ✨ 原生界面实拍预览

纯原生 PyObjC `AppKit` + `CoreGraphics` 构建，无 Electron 臃肿运行时，零焦点抢占。

| 实时流式悬浮胶囊（边说边出字 · 零抢焦点） | 全文纠错完成态（口语改口清理 · 原地无感替换） |
| :---: | :---: |
| <img src="docs/screenshots/01_hud_streaming.png" alt="实时流式悬浮胶囊" width="440" /> | <img src="docs/screenshots/03_hud_corrected.png" alt="全文纠错完成胶囊" width="440" /> |

| 状态监控、一键权限向导与测试沙盒 | 自由录制任意按键与双核心触发方式 |
| :---: | :---: |
| <img src="docs/screenshots/04_settings_status.png" alt="状态与权限" width="440" /> | <img src="docs/screenshots/05_settings_voice.png" alt="语音与快捷键" width="440" /> |

| 最新千问 Qwen3.5 / 3.8 模型切换与一键下载 | 网络安全专属热词、同音纠错与屏幕自动识词 |
| :---: | :---: |
| <img src="docs/screenshots/07_settings_models.png" alt="模型与引擎" width="440" /> | <img src="docs/screenshots/06_settings_vocab.png" alt="词库与纠错" width="440" /> |

---

## 🚀 核心特性

- **Universal 2 双芯原生全离线一体包**
  - 原生 C 启动器 `XsserInput` 与音频引擎 `libnative_audio.dylib` 均编译为 `arm64 + x86_64` Universal 2 胖二进制。
  - **Apple Silicon (`M1`–`M5`)**：自动启用 **MLX Metal GPU** 加速（`Qwen3-ASR-1.7B-bf16` + `Qwen3.5-4B-4bit` 静态前缀缓存）。
  - **Intel Mac (`x86_64`)**：自动无缝切换至 **`sherpa-onnx` (`Qwen3-ASR-0.6B-int8`) + `llama.cpp` (`Qwen3.5-4B-Q4_K_M.gguf`)**，老款 8GB 内存 Intel Mac 峰值内存仅 `~2.1 GB`。
- **边说边实时展示文字 + 智能双段式全文纠错**
  - **说话过程中**：悬浮毛玻璃胶囊每 `450ms` 实时流式出字；超过 `12s` 的长语音自动在平滑帧能量波谷处锁定前文，60 秒长语音依然保持 `< 250ms` 增量刷新。
  - **松手瞬间**：常规 GUI 编辑器约 `0.2–0.4s` 先贴入极速初稿，后台随即由 **`Qwen3.5-4B`** 执行全文纠错（果断删去半截作废改口如 `"任何模那个芯片" → "任何芯片"`、口吃卡顿与同音错字）并通过 AX 原子替换 / UTF-16 选区**原地无感更新为终稿**；在 `Ghostty`、`iTerm2`、`Terminal` 等终端内自动切换为全文纠错完成后一次性注入，严防误触回车执行命令。
- **任意按键自由录制 + 两种纯粹核心触发方式**
  - 点击设置中心 **"录制按键"**，即可自由绑定任意修饰键（如 `右 Option`、`Fn`、`右 Command`、`Caps Lock`）、功能键（`F1`–`F20`）、普通键或组合快捷键（如 `Option + Space`）。
  - **方式一（按住说话 · 松开结束）**：按住选定按钮开始录音，只要一松开该按钮即刻停止并完成识别上屏（内置长按 `autorepeat` 过滤与单修饰键 `< 0.4s` 组合快捷键防误触）。
  - **方式二（按一下开 · 再按停止）**：按一下选定按钮开始录音，再按一下同一按钮即刻停止并识别上屏（录音中按 `Esc` 可随时取消）。
- **网络安全与红蓝对抗术语高精度增强**
  - 内置 **360+ 条**高信噪比红蓝攻防、Web 安全、二进制逆向、云原生与 AI 工程专业词库，以及 **110+ 条**按语境触发的同音纠错规则。
  - 针对中英混说切英语发音前的气口停顿专项优化：自动消除误断句号与拆词（如 `"或者说是。 Pen test / pan test / bench test" → "或者说是 Pentest"`，`"cyber strike / saber strike" → "CyberStrike"`，`Cobalt Strike`、`Burp Suite`、`CodeQL`、`Webshell`、`Shellcode`、`Metasploit`、`Mimikatz`、`0-day`、`SSRF`、`RCE`、`WAF` 等精准还原）。
- **屏幕上下文动态英文识词 + 音素防幻觉熔断守卫**
  - 录音启动瞬时在本地扫描当前焦点窗口标题、输入框上文与可见屏幕文本（`AXStaticText`），自动提取词表外英文专有名词（如窗口中正在浏览的 `DMIT`、`ByteVirt`），实时注入声学前缀树、跨语种音素索引与纠错上下文。
  - 配备中文锚点槽位音素保真熔断器（`phonetic_matcher.py`）：严防大模型抢答提问、严防凭空捏造无关英文词或乱改非同音实词。

---

## 📦 一键下载与安装（Releases）

前往 [**GitHub Releases**](https://github.com/xsser/xsser-input/releases/latest) 选择适合你的安装包（支持 **macOS 12.0 Monterey 及以上**，Apple Silicon 与 Intel 通用）：

### 方式 A：全离线完整版（推荐 · 内置双芯运行时与全套千问离线模型，物理断网即装即用）

> 由于完整离线包内置双架构独立 Python 3.11 与全套 `Qwen3-ASR` + `Qwen3.5-4B` 离线权重（总计约 `8.6 GB`），而 GitHub Releases 限制单个附件 `≤ 2 GiB`，Release 中提供了 **macOS 官方原生分卷磁盘映像**：
> - `xsser-input-v5.2.0-macOS-Universal-Offline.dmg`（主卷）
> - `xsser-input-v5.2.0-macOS-Universal-Offline.002.dmgpart` ~ `.005.dmgpart`（数据分卷）

**双击图形安装步骤：**
1. 将上述 `.dmg` 主卷与所有 `.dmgpart` 分卷下载到**同一个文件夹**（如 `~/Downloads`）；
2. **直接双击第一个 `xsser-input-v5.2.0-macOS-Universal-Offline.dmg`** —— macOS Finder 会原生自动识别同目录下的分卷并挂载完整安装盘（无需任何终端合并命令）；
3. 双击盘内的 **`双击安装xsser输入法.pkg`**，按向导完成安装即可！

或者使用终端一行命令自动并发下载全部分卷、校验 `SHA-256` 并打开安装向导：

```bash
curl -fsSL https://github.com/xsser/xsser-input/releases/latest/download/install-offline.sh | bash
```

### 方式 B：轻量单文件直装版（Lite 版 · 单文件 `< 400 MB`）

如果目标 Mac 可正常联网，可直接下载单文件 **`xsser-input-v5.2.0-macOS-Universal-Lite.dmg`**，双击安装后在设置中心 **"模型与引擎"** 页按需点击 **"一键下载"** 拉取模型。

### 首次打开与本地权限说明

1. **未公证离线包首次放行**：若 macOS Gatekeeper 提示"无法验证开发者"，在安装包上**右键点击 → 打开**，或在终端执行一次：
   ```bash
   xattr -cr "/Applications/xsser输入法.app"
   ```
2. **三项系统权限透明说明**（安装完成后会自动弹出引导页，点亮绿色后自动热挂载，**无需重启应用**）：

| 系统权限 | 本地唯一用途（100% 绑定于 `xsser输入法.app`） |
| :--- | :--- |
| **麦克风 (Microphone)** | 按下触发键期间在本地内存采集 16kHz 语音流 |
| **辅助功能 (Accessibility)** | 将识别文字自动粘贴/原地更正到当前光标处，并本地读取窗口专有英文词 |
| **输入监控 (Input Monitoring)** | 全局监听你设定的语音触发按键（如 `右 Option` 或自定义按键） |

---

## 🧠 多档本地模型矩阵

默认内置最新一代轻量极速 **`Qwen3.5-4B`**，可在 **"设置中心 → 模型与引擎"** 中随时一键下载与热切换：

| 档位 | 模型仓库 (`mlx-community` / `GGUF`) | 离线体积 | 适用场景与硬件建议 |
| :--- | :--- | :---: | :--- |
| **语音主模型 (Apple Silicon)** | `Qwen3-ASR-1.7B-bf16` | `~3.5 GB` | 默认内置 · 中英粤日韩高精度声学识别 + 前缀树热词偏置 |
| **语音主模型 (Intel 跨芯)** | `sherpa-onnx-qwen3-asr-0.6B-int8` | `~0.7 GB` | 默认内置 · Intel Mac 低内存高速离线识别 |
| **超轻版纠错** | `Qwen3.5-0.8B-4bit` | `~0.6 GB` | 8GB 内存轻量设备极致省内存 |
| **轻量版纠错** | `Qwen3.5-2B-4bit` | `~1.6 GB` | 低延迟日常快速纠错 |
| **极速版纠错（默认内置）** | **`Qwen3.5-4B-4bit`** / **`Q4_K_M.gguf`** | **`~2.6–2.8 GB`** | **默认内置黄金甜点：速度（`~0.2–0.3s`）与网安术语/口语改口消解最佳平衡** |
| **增强版纠错** | `Qwen3.5-9B-4bit` | `~5.6 GB` | 16GB+ 内存进阶复杂长句重构 |
| **专业版纠错** | `Qwen3.6-27B-4bit` | `~15.0 GB` | 32GB+ 大内存工作站深度语境纠错 |
| **旗舰版纠错（最新大模型）** | `Qwen3.8-27B-4bit` | `~15.0 GB` | 32GB+ 大内存旗舰级复杂专业术语推理 |

---

## 🏗️ 本地双芯推理架构与性能实测

```mermaid
flowchart LR
    Mic["原生 AudioQueue<br/>16kHz 内存环形缓冲"] --> Stream["实时流式快解 (450ms)<br/>超 12s 能量波谷锁定前缀"]
    Stream --> HUD["零抢焦点悬浮胶囊<br/>边说边实时展示文字"]
    Mic --> Stage1["Stage 1 本地声学识别<br/>ARM64: MLX Qwen3-ASR-1.7B<br/>Intel: ONNX Qwen3-ASR-0.6B"]
    Screen["活跃窗口本地扫描 (<8ms)<br/>动态提取 OOV 英文专有词"] --> Stage1
    Stage1 --> Security["网安复合词与气口修正<br/>Pentest / CyberStrike (<0.15ms)"]
    Security --> Draft["Phase 1 极速初稿上屏<br/>(~0.25s - 0.4s)"]
    Security --> Phonetic["跨语种音素检索 + 频谱校验"]
    Screen --> Stage2["Stage 2 全文纠错<br/>Qwen3.5-4B (Prefix Cache)"]
    Phonetic --> Stage2
    Stage2 --> Guard["中文锚点音素防幻觉熔断器"]
    Guard --> Replace["Phase 2 原地无感替换终稿<br/>(终端应用一次安全注入)"]
```

### 跨芯片断网实测数据（`HF_HUB_OFFLINE=1` 物理隔离环境）

| 运行平台与后端 | Stage 1 初稿延迟 | Stage 2 全文纠错 (`Qwen3.5-4B`) | 常驻 / 峰值内存 (RSS) |
| :--- | :---: | :---: | :---: |
| **Apple Silicon (`arm64` · MLX Metal GPU)** | **`0.24s – 0.42s`** (`RTF ~0.08`) | **`0.18s – 0.34s`** (命中静态 Prefix Cache) | `~6.8 – 7.1 GB` |
| **Intel `x86_64` (ONNX INT8 + `llama-server` GGUF)** | **`0.31s – 2.0s`** | **`2.45s – 5.8s`** (单槽位 KV Cache + SSE4.2) | **`~2.1 GB`** (8GB 老款 Mac 流畅运行) |

---

## ⌨️ 终端 CLI 控制工具 (`voice`)

安装后自动配置全局 `voice` 命令，支持纯命令行查看状态与热切换配置：

```bash
voice status                       # 查看服务运行状态、硬件后端、当前模型、触发方式与最近识别记录
voice settings                     # 唤起原生可视化设置与词库中心窗口
voice mode [hold|toggle]           # 热切换触发方式：hold (按住说话·松开结束) / toggle (按一下开·再按停止)
voice lang [auto|zh|en|yue|ja|ko]  # 热切换识别语种（默认 auto 自动中英混输）
voice llm [on|off]                 # 开启或关闭全文纠错
voice vocab list                   # 查看专属热词列表
voice vocab add Pentest CyberStrike CodeQL  # 动态追加专属热词（保存即刻热生效，无需重启）
voice restart                      # 重启后台 LaunchAgent 守护服务
voice log -f                       # 实时追踪本地推理耗时与纠错日志
```

---

## 🛠️ 从源码构建通用安装包

如果你想自行审计源码并从零构建包含双架构独立 Python 3.11 运行时与全套离线模型的 Universal 2 `.app` / `.pkg` / `.dmg`：

```bash
git clone https://github.com/xsser/xsser-input.git
cd xsser-input

# 1. 编译 Universal 2 (arm64 + x86_64) 原生启动器与原生 AudioQueue 录音动态库
bash launcher/build_launcher.sh

# 2. 构建双架构独立 Python 3.11 运行时与静态链接 llama-server (arm64 + x86_64)
bash packaging/build_runtimes.sh

# 3. 下载并校验双架构离线千问模型资产 (MLX Qwen3-ASR-1.7B + Qwen3.5-4B & ONNX + GGUF)
bash packaging/build_models.sh

# 4. 运行全套双芯真音频端到端回归测试
./build/runtime/arm64/python/bin/python3 tests/test_engine_doubao.py

# 5. 组装 Universal 2 应用包、执行深度 Ad-hoc 签名并生成 .pkg 与 .dmg 安装盘
bash packaging/assemble_app_and_pkg.sh
```

构建产物将输出至 `dist/` 目录：
- `dist/xsser输入法.app`
- `dist/xsser输入法-Universal-Installer.pkg`
- `dist/xsser输入法-macOS-Universal-ARM-Intel.dmg`

---

## 📄 开源协议

本项目基于 [MIT License](LICENSE) 开源。内置及按需下载的千问系列语音与文本模型遵循 Qwen 官方对应模型开源许可协议。
