# PRISM

> **本地优先的个人环境感知与 AI 安防智能体** —— 灵感源自美剧《疑犯追踪》（*Person of Interest*）中的 **The Machine**。  
> 默认全部运行在本地（本地 LLM + 本地视觉/听觉模型），同时支持随时热切换云端 OpenAI 兼容 API（DeepSeek / 通义千问 / 自定义接口）。

---

## 目录

- [系统定位与架构](#系统定位与架构)
- [核心功能模块](#核心功能模块)
- [本地模型与云端 API 切换](#本地模型与云端-api-切换)
- [环境要求与安装指南](#环境要求与安装指南)
- [本地模型文件准备](#本地模型文件准备)
- [快速启动与日常使用](#快速启动与日常使用)
- [人物档案录入程序](#人物档案录入程序)
- [常用交互命令速查](#常用交互命令速查)
- [配置说明](#配置说明)
- [测试与诊断脚本](#测试与诊断脚本)
- [隐私与安全边界](#隐私与安全边界)

---

## 系统定位与架构

**核心设计原则：LLM 是大脑（推理与工具调度），常驻感知模块与工具是感官与手脚（本地确定性执行，不把每帧画面或每段音频都送给大模型）。**

```text
                    ┌──────────────────────────────────────────┐
   摄像头 (720p) ──▶│ 视觉常驻模块 (src/modules/vision.py)       │
                    │  人脸识别 · 全身姿态 · 开放词表识物 · 表情   │
                    └────────────────────┬─────────────────────┘
                                         │ 结构化线索 & 到访事件
                                         ▼
                    ┌──────────────────────────────────────────┐
                    │   多源风险引擎 (src/vision/risk.py)       │
                    │   + SQLite 记忆库 (data/events.db)        │
                    └────────────────────▲─────────────────────┘
                                         │ 声纹身份 · 转写 · 异常声响
                    ┌────────────────────┴─────────────────────┐
   麦克风 (16kHz) ─▶│ 听觉常驻模块 (src/modules/hearing.py)      │
                    │  Silero VAD → 声纹鉴权 → Whisper → 唤醒词  │
                    └────────────────────┬─────────────────────┘
                                         │ 唤醒后独立线程派发
                                         ▼
┌───────────────────┐   共享上下文   ┌──────────────────────────┐
│ POI 风格应用窗口   │◀────────────▶│ LangGraph Agent 调度大脑  │◀── Ollama 本地模型
│ (127.0.0.1:8765)  │   (唯一入口)   │ + 15+ 确定性本地工具       │    或 DeepSeek / Qwen /
│ + 终端 REPL       │               │ + Piper TTS 语音播报      │    任意 OpenAI 兼容 API
└───────────────────┘               └──────────────────────────┘
```

### 目录结构

```text
prism/
├── launch.py               # 主启动器（拉起 POI 独立应用窗口 + 终端 REPL，单实例保护）
├── main.py                 # 纯命令行 REPL 入口
├── enroll.py               # 独立「人物档案录入程序」（端口 8766，录入照片/声纹/档案）
├── config/
│   └── default.yaml        # 全系统配置文件（LLM 档位、视觉/听觉阈值、TTS 与端口）
├── requirements.txt        # Python 依赖清单
├── src/
│   ├── agent/              # LangGraph 状态图、滑动上下文窗口、LLM 工厂（本地/API 切换）
│   ├── audio/              # VAD、切段器、声纹提取、Whisper ASR、唤醒词、Piper/SAPI TTS
│   ├── memory/             # SQLite 持久化（事件流、人物档案、人脸/声纹向量、长期事实）
│   ├── modules/            # 常驻模块（camera / microphone / vision / hearing / web_ui / app_window）
│   ├── tools/              # 暴露给 LLM 的确定性工具门面
│   ├── vision/             # 人脸、姿态、YOLO-World 识物、词表、表情、轨迹、行为分析、风险引擎
│   ├── web/                # FastAPI 后端（MJPEG + SSE + JSON）与零外链 POI 风格前端
│   ├── conversation.py     # CLI 与网页共用的唯一对话入口
│   └── paths.py            # 统一绝对路径与第三方缓存导流（防止塞满 C 盘）
├── scripts/                # 环境自检 (check_*)、真机诊断 (diag_*) 与单元测试 (test_*)
└── data/                   # 运行时数据（已加入 .gitignore，不会提交到仓库）
```

---

## 核心功能模块

### 1. 视觉感知与多源风险引擎（`vision` 模块）

视觉推理全部跑在 **CPU** 上，显存完整留给本地大语言模型：

- **人脸识别（InsightFace `buffalo_s`）**：区分已登记人物、模糊带（仅记录最接近候选，不误认）与陌生人；支持连续确认帧迟滞（避免刷屏）、离开超时判定及陌生人聚类冷却。
- **人体姿态与行为分析（YOLOv8n-pose + `src/vision/behavior.py`）**：以**身位/秒**（而非像素/秒）衡量画面相对速度，识别快速移动、举手、弯腰/下蹲、挥手并快速靠近他人等动作线索。
- **开放词表危险物品检测（YOLO-World + `src/vision/vocab.py`）**：已离线烘焙自定义英文词表（不依赖运行时联网下载 CLIP），将物品分为 `weapon`（刀/剪刀/棍棒/锤子等可作凶器物）、`hazard`（明火/烟雾）与通用 `object`。
- **低置信度辅助表情（FER+ ONNX）**：仅在画面头框上作为参考提示展示，**完全不参与风险等级加权**。
- **多源风险引擎（`src/vision/risk.py`）**：
  - **单条线索绝不触发高风险**：`high` 等级结构性要求至少 **2 个独立来源**（听觉 / 物品 / 动作 / 身份 / 记忆 / 时钟）共同佐证，杜绝厨房拿菜刀等孤立误报。
  - **同类线索不叠加**：同一来源只取最高权重条目。
  - **8 秒上下文窗口 + 迟滞冷却**：结合“陌生人 + 凶器”、“深夜 + 家里无人 + 异常响声”等上下文综合评级，避免告警风暴。

### 2. 听觉感知、声纹门禁与语音播报（`hearing` 模块 + `speaker`）

流水线按严格顺序执行：**`Silero VAD 语音切段` → `WeSpeaker 声纹鉴权` → `Faster-Whisper 双遍简体转写` → `唤醒词匹配` → `独立线程派发给 Agent` → `Piper TTS 语音回答`**。

- **声纹前置门禁**：先核对说话人身份再触发唤醒，陌生人说出唤醒词不会驱动你的 Agent。
- **双遍转写策略**：第一遍强制简体中文输出；第二遍针对当前唤醒词偏置解码器，提升短唤醒词召回率。
- **回声自激抑制**：播报期间由 `speaker` 维护静音门禁窗口，防止系统把自己的回复当成新一轮语音唤醒。

### 3. 常驻模块与资源释放

常驻模块支持热启停，关闭时真正释放摄像头句柄、麦克风租约、工作线程与端口：

| 模块 | 职责 | 默认状态 |
|------|------|----------|
| `web` | POI 风格网页界面（实时 MJPEG 画面 + 态势面板 + 边栏对话） | **核心模块（始终启动）** |
| `app_window` | Edge `--app` 无地址栏独立应用窗口（关窗即退出整个系统） | 启动器下自动开启 |
| `vision` | 摄像头采集、人脸/姿态/识物/风险引擎与自动写记忆 | 开关控制（持久化于 `data/modules.json`） |
| `hearing` | 麦克风采集、VAD、声纹、Whisper 转写与语音唤醒 | 开关控制（持久化于 `data/modules.json`） |

### 4. 已注册 Agent 工具

工具层保持轻薄，只向 LLM 暴露职责不重叠的确定性能力：

- **记忆与时间**：`get_current_time`、`log_note`、`query_events`、`query_timeline`、`find_person`、`who_is_home`、`remember`
- **视觉与听觉**：`camera_snapshot`、`camera_status`、`face_register`、`object_detect`、`mic_record`、`speech_to_text`
- **动作输出**：`notify`（桌面通知）、`save_file`

---

## 本地模型与云端 API 切换

PRISM 通过 `src/agent/llm_factory.py` 统一管理模型配置档，**既可以 100% 本地离线运行，也可以随时切到云端 API**。

### 方式一：本地 Ollama（默认，零费用、隐私不出本机）

安装 [Ollama](https://ollama.com/download) 并拉取支持原生工具调用的模型（默认配置为 `qwen3.5:9b`，并在 `config/default.yaml` 中显式锁定 `num_ctx: 32768` 以防止 12GB 显存溢出）：

```bash
ollama pull qwen3.5:9b
```

### 方式二：接入云端 API（DeepSeek / 通义千问 / 任意 OpenAI 兼容接口）

`config/default.yaml` 已预置三个云端档位，密钥全部通过环境变量读取，**不要把 Key 写死进配置文件**：

```powershell
# PowerShell（永久写入当前用户环境变量，重开终端生效）
setx DEEPSEEK_API_KEY "sk-your-deepseek-key"
setx QWEN_API_KEY "sk-your-dashscope-key"

# 如需接入其他 OpenAI 兼容服务商（如 OpenAI / OpenRouter / SiliconFlow / OneAPI）：
# 先编辑 config/default.yaml 的 llm.profiles.custom，再设置：
setx CUSTOM_API_KEY "sk-your-custom-key"
```

切换方式（三选一）：

1. **运行期热切换（推荐，无需重启）**：在终端或网页边栏直接输入 `/llm deepseek`、`/llm qwen_api`、`/llm custom` 或切回 `/llm ollama`。
2. **启动参数指定**：`python launch.py --llm deepseek`
3. **修改默认档位**：将 `config/default.yaml` 中 `llm.provider` 改为对应档名。

---

## 环境要求与安装指南

- **操作系统**：Windows 10 / 11（独立应用窗口基于系统自带 Edge `--app`，无需安装 Electron / pywebview）
- **Python**：推荐 **Python 3.11 – 3.13**（`pyaudio`、`onnxruntime`、`insightface` 轮子生态最完整）
- **硬件建议**：
  - 使用本地 `qwen3.5:9b`：建议 12GB+ 显存 GPU；若无独立 GPU，建议换更小本地模型（如 4B）或直接切到云端 API。
  - 普通 USB/内置摄像头与麦克风（无外设也可仅用文字对话与归档查询）。

### 安装步骤

```powershell
git clone https://github.com/Flavius-21/prism.git
cd prism

python -m venv venv
.\venv\Scripts\activate

# 安装依赖（国内网络可加 -i https://pypi.tuna.tsinghua.edu.cn/simple）
pip install -r requirements.txt
```

> **提示**：为了避免模型与依赖缓存塞满 C 盘，`src/paths.py` 会自动把 `MPLCONFIGDIR`、`YOLO_CONFIG_DIR`、`TORCH_HOME`、`HF_HOME`、`PIP_CACHE_DIR` 导流到模型根目录下。你可以通过环境变量 `PMA_MODELS_DIR` 自定义模型根目录（默认 `D:/ai-models`）。

---

## 本地模型文件准备

模型权重体积较大，不随代码仓库分发。所有权重统一存放在 `PMA_MODELS_DIR`（默认 `D:\ai-models`，可在启动前执行 `setx PMA_MODELS_DIR "E:\ai-models"` 修改）：

```text
<PMA_MODELS_DIR>/
├── insightface/
│   └── models/
│       └── buffalo_s/                          # InsightFace 人脸检测与识别 (~122MB)
├── ultralytics/
│   └── weights/
│       ├── yolov8n.pt                          # 通用 COCO 目标检测（工具用）
│       ├── yolov8n-pose.pt                     # 17 关键点人体姿态估计 (~6.8MB)
│       ├── yolov8s-worldv2.pt                  # YOLO-World 原版权重（烘焙原料）
│       └── yolov8s-worldv2-pma.pt              # 烘焙好自定义词表的离线权重（运行期使用）
├── emotion/
│   └── emotion-ferplus-8.onnx                  # FER+ 8 分类表情 ONNX (~35MB，可选辅助)
├── silero/
│   └── silero_vad.onnx                         # Silero VAD 语音活动检测 (~2.2MB)
├── voiceprint/
│   └── wespeaker-resnet34-waveform.onnx        # WeSpeaker 声纹特征提取 ONNX
├── whisper/
│   └── faster-whisper-base/                    # CTranslate2 格式 Faster-Whisper 本地目录
└── piper/
    ├── zh_CN-huayan-medium.onnx                # Piper 中文语音合成模型（缺失时自动回落 Windows SAPI）
    └── zh_CN-huayan-medium.onnx.json
```

> **关于 YOLO-World 离线词表烘焙**：若修改了 `src/vision/vocab.py` 中的检测词表，或首次从原版 `yolov8s-worldv2.pt` 生成离线权重，运行：
> ```powershell
> python scripts/bake_world_vocab.py
> ```

---

## 快速启动与日常使用

```powershell
# 推荐：拉起 POI 独立应用窗口 (http://127.0.0.1:8765) + 终端 REPL
python launch.py

# 仅终端命令行模式（排障或无界面场景）
python main.py
# 或：
python launch.py --no-ui

# 指定使用云端 API 启动
python launch.py --llm deepseek
```

**退出机制**：关闭 POI 应用窗口、关闭终端窗口、或在终端输入 `/quit` 三者等价，系统都会按顺序安全停止所有常驻模块，彻底释放摄像头、麦克风与端口，不留孤儿浏览器进程。

---

## 人物档案录入程序

录入人脸、声纹和人物基础信息（身份角色、备注等）无需启动整个监控主程序，直接运行独立录入程序即可：

```powershell
python enroll.py              # 启动独立录入窗口 (http://127.0.0.1:8766)
python enroll.py --no-ui      # 仅启动本地服务，在浏览器手动打开
python enroll.py --port 8790  # 指定其他端口
```

- 支持**上传照片**或**现场摄像头采集**录入人脸（带多张照片两两一致性校验，防脏样本入库）。
- 支持**上传音频**或**现场念三遍句子**录入声纹（带净语音时长、语音占比与三遍一致性门槛）。
- 与主程序共享同一个 `data/events.db`，两者可以同时开启。

---

## 常用交互命令速查

在终端 REPL 或网页右侧边栏中均可输入以下命令：

| 命令 | 说明 |
|------|------|
| `/llm` | 查看当前使用的模型及所有可用配置档 |
| `/llm <档名>` | 实时热切换模型（如 `/llm deepseek`、`/llm ollama`） |
| `/modules` | 查看常驻模块状态、依赖及开关原因 |
| `/modules on vision` | 开启视觉监控模块（摄像头启动） |
| `/modules off vision` | 关闭视觉监控模块（真正释放摄像头句柄） |
| `/modules on hearing` | 开启听觉模块（麦克风 + 声纹 + 唤醒词） |
| `/modules off hearing` | 关闭听觉模块（释放麦克风） |
| `/modules check <名>` | 仅检查模块依赖是否齐全，不启停 |
| `/voice` | 查看声纹状态与当前唤醒词 |
| `/voice enroll <人名>` | 终端交互式录声纹（连念 3 遍） |
| `/voice test` | 说一句话测试声纹识别结果（不写记忆库） |
| `/voice list` / `/voice drop <人名>` | 列出或删除某人的声纹 |
| `/voice wake [新唤醒词]` | 查看或立即修改唤醒词 |
| `/voice reply [on\|off]` | 开启或关闭语音播报回复 |
| `/clear` | 清空当前对话上下文窗口 |
| `/help` / `/quit` | 显示帮助 / 干净退出整个系统 |

---

## 配置说明

全部可调参数均集中在 [`config/default.yaml`](config/default.yaml)，且每个核心阈值都附有实测依据注释：

- `llm.*`：默认模型档位、Ollama 上下文大小 `num_ctx`、云端 OpenAI 兼容配置档。
- `sensors.camera` / `sensors.microphone`：摄像头索引/分辨率/帧率、麦克风设备索引（若系统默认误选了「立体声混音」，可先跑 `scripts/diag_audio_devices.py` 定位真实麦克风索引）。
- `vision.*`：推理间隔 `detect_interval_ms`、CPU 线程数、人脸匹配/模糊/陌生人阈值、确认帧数、运动检测阈值。
- `hearing.*`：VAD 切段参数、声纹模型文件名与阈值、Whisper 转写参数、唤醒词、是否派发给 Agent、是否语音回复。
- `speaker.*`：Piper 语音模型、语速 `rate`、段落停顿 `paragraph_break_ms`。

---

## 测试与诊断脚本

`scripts/` 目录下内置了三类实用脚本（不依赖 pytest，直接 `python scripts/xxx.py` 运行）：

- **环境自检**：`check_vision_env.py`、`check_audio_env.py`、`check_behavior_env.py` —— 一次性检查依赖包、模型文件与硬件端点。
- **真机诊断**：`diag_camera_fps.py`、`diag_audio_devices.py`、`diag_voiceprint.py`、`diag_asr_quality.py`、`diag_behavior.py`、`diag_speaker.py` —— 用于标定你当前摄像头与麦克风的真实阈值和延迟。
- **单元测试**：`test_risk.py`、`test_behavior.py`、`test_profile.py`、`test_hearing_module.py`、`test_page_overlay.py` 等 —— 离线验证核心算法与页面逻辑。

---

## 隐私与安全边界

1. **仅绑定本机回环地址**：Web 界面与录入界面默认只监听 `127.0.0.1`（`8765` / `8766`），请勿随意改为 `0.0.0.0` 暴露到局域网或公网；若需远程访问，请通过 SSH 隧道或加密 VPN（如 Tailscale / WireGuard）。
2. **数据隔离**：摄像头快照、录音、事件库、人物生物特征向量与浏览器配置全部保存在本地 `data/` 目录中，已被 `.gitignore` 忽略。
3. **合规提醒**：本项目仅用于个人学习、极客实验及本人私人空间的本地化智能安防探索。使用人脸/声纹识别功能时，请务必遵守当地隐私保护法规，不得在未经知情同意的情况下对他人进行录制或监控。
