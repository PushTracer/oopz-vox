# OopzVox (`oopz-vox`) — Oopz 多功能语音 + 文字机器人

[![CI](https://github.com/pushtracer/oopz-vox/actions/workflows/ci.yml/badge.svg)](https://github.com/pushtracer/oopz-vox/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Plugins](https://img.shields.io/badge/Plugins-Music%20%7C%20Apex%20%7C%20Deadlock%20%7C%20AI%20Chat-orange)

> Python 包名与 CLI 命令沿用 **`oopz-mus`**，以便无缝兼容既有 Docker 镜像与本地部署。

基于 **`oopz-sdk` + 无头 Chromium / 声网 Agora RTC + B站音源 (`yt-dlp`) + 本地离线 SenseVoice ASR (`sherpa-onnx`) + 可插拔插件架构** 构建的跨平台 Oopz 机器人（优先适配 Linux 服务器，同时兼容 Windows），集 **语音/打字点歌**、**Apex Legends / Deadlock 战绩卡片** 与 **独立 AI 语音对话（含 CosyVoice2 音色克隆）** 于一体。

## 核心特性

* **纯协议无头语音推拉流（方案 A）**：无需运行桌面客户端、无需虚拟声卡，支持 Linux 无界面服务器 7×24 小时挂机。
* **打字点歌 + 语音点歌双模式**：
  * **打字**：支持 `/play`、`点歌`、`/search`（回复数字 1-5 选歌）、`/playnext`（插播）、`/skip`、`/pause`、`/vol`、`/list`、`/mode` 等。
  * **语音**：实时订阅语音频道内其他成员的独立音频轨（与机器人自身放歌轨道天然隔离、无回声），经过抗混叠降采样 + AGC 增益/静音填充预处理后进入本地 VAD 断句 + **SenseVoice-Small** 离线识别（支持 `--fp32` 高精度模式与中英混杂识别），支持唤醒词防误触与语音指令自动压低音乐音量（Ducking）。
* **B站音源 + 本地缓存**：支持关键词搜歌、BV/AV 号及 `b23.tv` 短链直放；内置 B站 WBI 签名与磁盘 LRU 缓存，并通过本机回环 HTTP 服务流式推送给无头浏览器。
* **智能进退房**：打字点歌时自动检测并跟随点歌人进入其所在语音频道；频道内无人超过设定时长后自动暂停并退出。
* **插件化隔离架构**：`MusicPlugin`（`priority=10`）、`ApexPlugin`（`priority=20`）、`DeadlockPlugin`（`priority=25`）、`AiChatPlugin`（`priority=50`）通过 `PluginRouter` 隔离调度，单插件异常互不影响。
* **Deadlock（死锁）战绩档案 & 英雄胜率榜卡片**：
  * 免 API Key 国内直连 `api.deadlock-api.com`，默认开箱即用，自动拉取简体中文英雄名、段位徽章与最近对局数据。
  * 支持 Steam 好友码（SteamID3）、SteamID64、Steam 个人页链接或昵称绑定（持久化至 `data/deadlock_bindings.json`），支持 `/dl search <昵称>` 排查重名账号，支持 `@队友` 与语音/AI 查战绩。
  * 本地无头 Chromium 2× 高清 PNG 渲染（外部模板热加载目录 `data/templates/deadlock/`，默认东八区 `UTC+8` 时间）。
* **Apex Legends 电竞战绩档案卡片**：
  * 支持打字与语音查战绩、实时地图轮换与全平台猎杀线，经由本地无头 Chromium 渲染为 **2× Retina 高清 PNG**（默认东八区 `UTC+8` 时间）。
  * 内置 **39 枚游戏原版高清 PNG 徽章**（骷髅海、2K~4K 伤害锤、刺客 1~4 把刀、猎杀者、全能大师、10·10·10 团队合作等），以 Base64 内嵌直出，国内离线零延迟展示；未收录徽章自动回退矢量图腾。
  * 支持 **EA 数字 UID 防重名绑定**（UID 仅保存在本地 `data/apex_bindings.json` 用于精准查号，不渲染在战绩图上）以及 `@队友` 查他人战绩。
  * 支持 **外部 HTML 模板热加载**（`data/templates/apex/*.html`），宿主机/容器内修改保存即生效。
* **独立 AI 聊天与语音说话插件（可选，默认关闭）**：兼容 OpenAI 格式接口（DeepSeek / OpenAI / 通义千问 / Moonshot / 本地 Ollama 等），内置本机器人真实系统知识库与实时帮助注入；**支持 AI 语音/文字直接执行机器人系统操作**（点歌/插播/切歌/调音量/切换循环模式、查发 Apex 战绩/地图/猎杀线高清卡片、进退语音频道以及切换语言/音色/联网/追问设置）；支持在 Oopz 频道直接云端修改**人格提示词**（`/ai prompt`）、**语音激活词**（`/ai wake`）、**外挂联网检索**（`/ai search`）、**热切模型**（`/ai model`）、**连续追问窗口**（`/ai followup`）、**ASR 纠偏词表**（`/ai fix`）与**强制中/日/英回复及语音播报语言**（`/ai lang zh|ja|en`），所有更改自动持久化至 `data/ai_settings.json`；独立第二音轨 TTS 支持 **本地 GPU `CosyVoice 2-0.5B` 音色克隆** / Edge-TTS 多语种自动兜底 / OpenAI TTS。

---

## 快速部署

### 方式一：Linux 服务器一键安装（推荐）

```bash
chmod +x scripts/setup_linux.sh
./scripts/setup_linux.sh
```

脚本会自动完成：
1. 安装 `ffmpeg`（如使用 Debian/Ubuntu）
2. 创建 `.venv` 并安装 `oopz-mus` 与本地语音识别依赖 `sherpa-onnx`
3. 安装 Playwright Chromium 及 Linux 运行库
4. 从国内加速镜像自动下载 `SenseVoice-Small (int8)` 与 `silero_vad.onnx` 模型到 `data/models/`
5. 生成 `.env` 和 `config.yaml`

填好 `.env` 后启动：

```bash
source .venv/bin/activate
oopz-mus
```

### 方式二：Docker 部署（Linux 服务器）

1. 先在宿主机下载本地 ASR 模型（或启动后在容器内执行；追求更高中文识别率可加 `--fp32`）：
   ```bash
   python3 scripts/download_asr_model.py
   # 可选高精度 FP32 模型：
   # python3 scripts/download_asr_model.py --fp32
   ```
2. 复制并填写配置：
   ```bash
   cp .env.example .env
   cp config.example.yaml config.yaml
   ```
3. 构建并启动服务（按服务器实际版本二选一）：
   ```bash
   # Docker Compose v2
   docker compose up -d --build && docker compose logs -f

   # 旧版 docker-compose v1
   docker-compose up -d --build && docker-compose logs -f
   ```

> **开发 / 免重打包更新 `src/` 技巧（节省构建时间和系统盘空间）：**  
> 如果基础镜像已构建过（内含全部 Python 依赖和 Chromium），后续修改仓库里的 Python 代码或模板时，无需每次 `docker build`，可直接挂载本地源码目录启动：
> ```bash
> docker rm -f oopz-mus 2>/dev/null || true
> docker run -d --name oopz-mus --restart unless-stopped --shm-size=1g \
>   --env-file .env \
>   -e PYTHONPATH=/app/src \
>   -v "$(pwd)/src/oopz_mus:/app/src/oopz_mus:ro" \
>   -v "$(pwd)/config.yaml:/app/config.yaml:ro" \
>   -v "$(pwd)/data:/app/data" \
>   bot-oopz-mus
> ```
> （请将 `bot-oopz-mus` 替换为你本机实际的镜像名，可通过 `docker images` 查看。）  
> 之后每次同步完 `src/`，只需 `docker restart oopz-mus` 即可生效；同步时**不要删除/覆盖整个 `data/`**（内含模型和绑定数据）。若容器以 root 创建了 `data/` 子目录导致 VS Code 报 `EACCES`，可修正归属权：`docker exec oopz-mus chown -R "$(id -u):$(id -g)" /app/data`；磁盘缓存紧张时可运行 `docker builder prune -f && docker image prune -f`。

### 方式三：Windows 本地运行

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[all]"
python -m playwright install chromium
python scripts/download_asr_model.py

Copy-Item .env.example .env
Copy-Item config.example.yaml config.yaml
# 编辑 .env 填入 Oopz 小号及可选插件配置后运行：
oopz-mus
```

> 仅需基础打字/语音点歌时，可按需安装 `pip install -e ".[asr]"` 或 `pip install -e .`（后者需在 `config.yaml` 中将 `asr.enabled` 设为 `false`）。

---

## 账号登录与插件配置（`.env` / `config.yaml`）

> **配置生效优先级**：`代码默认值 < config.yaml < .env 环境变量`。[config.example.yaml](config.example.yaml) 仅为模板参考（程序不读取），所有参数修改请务必编辑 **`config.yaml`** 或 **`.env`**。

建议使用专门注册的 **Oopz 小号** 作为机器人账号，在 `.env` 中二选一配置：

1. **账号密码直接登录（最省心）**：
   ```env
   OOPZ_LOGIN_PHONE=你的小号手机号
   OOPZ_LOGIN_PASSWORD=你的小号密码
   OOPZ_LOGIN_METHOD=auto
   ```
2. **使用 `oopz-login` 提取凭据（适合遇验证码/风控时在本地提取后复制到服务器）**：
   ```bash
   oopz-login --phone 你的小号手机号 --headful --print-env bash
   ```
   将输出的 `OOPZ_DEVICE_ID`、`OOPZ_PERSON_UID`、`OOPZ_JWT_TOKEN`、`OOPZ_PRIVATE_KEY` 填入 `.env` 即可。

3. **可选插件环境变量（`.env`）**：
   * **Apex 战绩卡片**：从 [Apex Legends API Portal](https://portal.apexlegendsapi.com/) 申请免费密钥后填入 `APEX_API_KEY=`（填入后自动启用，`api.mozambiquehe.re` 国内可直连；如遇特殊网络环境可另设 `APEX_PROXY=`）。
   * **AI 对话**：填入 `AI_ENABLED=true`、`AI_API_KEY=`（按需配置 `AI_API_BASE_URL=`、`AI_MODEL=`），更多参数见 [config.example.yaml](config.example.yaml)。

---

## 使用指令

### 1. 音乐打字指令（在 Oopz 文字频道发送）

| 指令 | 别名 | 说明 |
| :--- | :--- | :--- |
| `/play <歌名/BV号/链接>` | `/p`、`点歌 <歌名>` | 搜索 B站并加入队列（直链支持长歌单视频、自动展开多P与收藏夹） |
| `/playlist <链接/BV号>` | `/pl`、`播放歌单`、`导入歌单`、`合集` | 批量导入 B站多P视频、合集（Season）或公开收藏夹 |
| `/playnext <歌名>` | `/pn`、`插播 <歌名>` | 插入到队列下一首播放 |
| `/search <关键词>` | `/s`、`搜歌 <关键词>` | 列出前 5 首结果，60 秒内直接回复 `1`~`5` 点播 |
| `/seek <分:秒/+30/-15>` | `跳转`、`空降`、`快进`、`后退` | 跳转播放进度（支持绝对时间 `15:30` 与相对快进/后退） |
| `/skip` | `/n`、`切歌`、`下一首` | 跳过当前歌曲 |
| `/pause` / `/resume` | `暂停` / `继续` | 暂停或恢复播放 |
| `/stop` | `停止` | 停止播放并清空队列 |
| `/list` | `/q`、`歌单`、`队列` | 查看当前播放和待播列表 |
| `/np` | `当前播放` | 查看当前曲目与播放进度 |
| `/remove <序号>` | `移除 <序号>` | 移除待播队列中指定歌曲 |
| `/clear` | `清空` | 清空待播队列 |
| `/vol <0-100>` | `音量 50`、`大声点`、`小声点` | 调整播放音量 |
| `/mode <模式>` | `模式 单曲/列表/随机/顺序` | 切换播放模式 |
| `/join [频道ID]` | `进房` | 进入你所在的语音频道（或指定频道 ID） |
| `/leave` | `退房` | 退出语音频道 |
| `/voice <on/off>` | `语音点歌 开/关` | 开关语音频道语音识别点歌 |
| `/help` | `帮助` | 查看帮助菜单 |

### 2. 音乐语音指令（在语音频道直接说话）

默认开启唤醒词防误触（可在 `config.yaml` 的 `asr.wake_words` 自定义），同时支持直接说“点歌 xxx”：

* **点歌 / 插播**：「小欧 播放晴天」、「点歌 周杰伦 稻香」、「小欧 插播孤勇者」
* **播放控制**：「小欧 切歌」、「小欧 下一首」、「小欧 暂停」、「小欧 继续」、「小欧 停止播放」
* **音量调节**：「小欧 大声点」、「小欧 小声点」、「小欧 音量调到五十」
* **循环模式**：「小欧 单曲循环」、「小欧 列表循环」、「小欧 随机播放」
* **房间控制**：「小欧 退房」

### 3. Apex Legends 战绩卡片（打字 + 语音）

| 指令 | 别名 | 说明 |
| :--- | :--- | :--- |
| `/apex bind <EA名\|uid:数字UID> [平台]` | `绑定apex <EA名>`、`绑定战绩` | 绑定个人 Apex 账号（支持 `PC` / `PS4` / `X1` / `SWITCH`） |
| `/apex unbind` | `解绑apex`、`解绑战绩` | 解除当前 Oopz 账号的绑定 |
| `/apex [EA名\|@队友\|uid:数字UID]` | `查战绩`、`我的战绩`、`apex战绩` | 生成个人、@队友或指定玩家的高清战绩档案图 |
| `/apex map` | `现在什么图`、`排位什么图`、`查地图` | 生成排位 / 匹配 / 混合模式实时地图轮换图 |
| `/apex pred` | `猎杀线`、`猎杀分数线`、`顶猎线` | 生成全平台猎杀者最低 RP 门槛图 |

* **语音唤醒查询**：在语音频道直接说「小欧 查战绩」「小欧 现在什么图」「小欧 查猎杀线」，会自动推送高清卡片并在频道内播报简短摘要。
* **重名账号如何用 UID 精准绑定**：
  1. 打开 [Apex Legends Status](https://apexlegendsstatus.com/) 搜索自己账号（同名玩家可点页面 `deep search` 通过等级、段位、常用传奇分辨）。
  2. 点击玩家名上方的 `PC`（或对应平台）按钮，浏览器地址栏/链接中的 `https://apexlegendsstatus.com/profile/uid/PC/<一串数字>` 末尾数字即为你的 **EA UID**。
  3. 在频道发送 `/apex bind uid:<数字UID>` 完成绑定（UID 仅保存于本地 `data/apex_bindings.json` 用于校验查询，**不会**渲染到战绩图上）。
* **外部 HTML 模板热加载**：
  * 首次启动会把默认模板释放到 `data/templates/apex/`（`player_card.html`、`map_card.html`、`predator_card.html`），直接编辑保存即可在下一次查询时实时生效，无需重启。
  * 若后续更新了仓库里的默认模板，先清理旧文件再重启容器即可重新释放最新模板：
    ```bash
    docker exec oopz-mus rm -f /app/data/templates/apex/*.html && docker restart oopz-mus
    ```

### 4. Deadlock（死锁）战绩卡片（免 Key，打字 + 语音 + AI）

| 指令 | 别名 | 说明 |
| :--- | :--- | :--- |
| `/dl bind <SteamID\|好友码\|昵称>` | `绑定死锁 <...>`、`死锁绑定` | 绑定个人死锁 Steam 账号（支持 SteamID3 / SteamID64 / Steam 链接 / 昵称） |
| `/dl unbind` | `解绑死锁`、`死锁解绑` | 解除当前 Oopz 账号的死锁绑定 |
| `/dl [Steam名\|@队友\|SteamID]` | `/deadlock`、`死锁战绩`、`查死锁` | 生成个人、@队友或指定玩家的死锁高清战绩卡（段位、总胜率、KDA、分均魂数、Top 4 常用英雄与近 8 场战绩） |
| `/dl meta` | `死锁英雄榜`、`死锁胜率`、`死锁强势英雄` | 生成近 14 天全服英雄胜率榜高清卡片 |
| `/dl search <Steam名>` | `/dl 搜 <Steam名>` | 搜索同名 Steam 玩家及对应数字 Account ID，方便精准绑定 |

* **语音 / AI 唤醒查询**：直接说「小欧 查死锁战绩」「小欧 死锁英雄榜」，或用 AI 唤醒词说「洛琪希，查一下我的死锁战绩 / 死锁现在什么英雄厉害」，自动推送高清卡片并语音播报摘要。
* **外部 HTML 模板热加载**：首次启动自动释放默认模板至 `data/templates/deadlock/`（`player_card.html`、`meta_card.html`），编辑保存即生效。

### 5. AI 聊天与语音对话（可选，支持本地 GPU CosyVoice2 音色克隆）

* 在 `.env` 中设置 `AI_ENABLED=true` 并填入 `AI_API_KEY`（或在 `config.yaml` 的 `ai:` 段配置）即可启用。
* **文字触发**：使用 `/ai`、`/chat`、`!ai`、`问` 前缀，或直接 `@机器人` 对话（音乐与 Apex 指令优先级更高，未命中时交由 AI 处理）。
* **语音触发**：在语音频道中以激活词（默认「小欧」「AI」等，可用 `/ai wake` 云端随时修改）开口提问，AI 会通过独立第二音轨 TTS 播报回答；喊「别说了 / 闭嘴 / 黙って / shut up」或发送 `/ai stop` 仅停播语音，不影响放歌。
* **云端热管理指令（全部免重启生效并持久化至 `data/ai_settings.json`）**：

  | 指令 | 别名 | 说明 |
  | :--- | :--- | :--- |
  | `/ai prompt` | `/ai 人设` | 查看当前人格提示词、激活词、语言与音色 |
  | `/ai prompt <新提示词>` | `/ai prompt set <...>` | 云端修改 AI 人格提示词（自动清空旧对话记忆） |
  | `/ai prompt append <规则>` | `/ai prompt 追加 <...>` | 在当前人格末尾追加一条规则 |
  | `/ai prompt reset` | `/ai prompt 重置` | 恢复 `config.yaml` 默认人格提示词 |
  | `/ai wake` | `/ai 激活词`、`/ai 唤醒词` | 查看当前 AI 语音激活词列表（已内置中文拼音 + 模糊音容错） |
  | `/ai wake set <词1> <词2>` | `/ai wake <词1> <词2>` | 替换 AI 语音激活词（如只配 `洛琪希` 也能自动命中 `洛奇西 / 洛奇夕 / 若琪希`） |
  | `/ai wake add <词>` / `del <词>` | `新增` / `删除` / `reset` | 增删或恢复默认 AI 语音激活词 |
  | `/ai search <auto\|on\|off\|test 词>` | `/ai 联网`、`/ai 搜索` | 开关或测试外挂联网热梗检索（默认 `auto` 免 Key 走 Bing 中文 + 萌娘百科，热梗/新闻/“查一下”自动联网，普通闲聊 0 延迟；可选配博查/Tavily Key） |
  | `/ai model <模型名\|reset>` | `/ai 模型` | 云端查看或热切换当前接口的模型名（无需重启容器） |
  | `/ai followup <on\|off\|秒数>` | `/ai 连续对话`、`/ai 追问` | 开关或设置连续对话免唤醒窗口（默认 **15 秒**内同一说话人追问无需重复喊激活词） |
  | `/ai fix <list\|add 错=对\|del\|clear>` | `/ai 纠错`、`/ai 词表` | 云端配置 ASR 语音纠偏替换词表（如 `/ai fix add 魔发都市=魔法都市`），在唤醒匹配与发给 LLM 前自动生效 |
  | `/ai lang <zh\|ja\|en>` | `/ai 语言 <中文\|日语\|英语>` | 切换强制输出与语音语言（**无论你说什么语言，AI 均用指定语言回复与播报**，并自动适配 CosyVoice2 跨语种指令与 Edge-TTS 对应语种音色） |
  | `/ai voice <list\|音色名\|on\|off>` | `/ai 音色` | 查看/热切换本地克隆音色（记住重启），或开关语音对话 |
* **本地 GPU 音色克隆（CosyVoice 2-0.5B / GTX 1080 Ti FP32 解耦方案）**：
  1. 在宿主机运行一键安装脚本（仅在 `/home` 建独立 Python 3.10 `cosyvoice` conda 环境与下载权重，**不改动也不膨胀 `oopz-mus` Docker 镜像**；默认使用南大 PyTorch `cu121` 镜像、阿里云 PyPI、自动处理 `setuptools<81`、`tiktoken==0.8.0` 与 `pyarrow==18.1.0`（兼容 Ubuntu 18.04 / GLIBC 2.27），并安装 `HyperPyYAML`/`conformer`/`diffusers`/`transformers`/`onnxruntime-gpu==1.19.2`/新版 `wetext` 与 ModelScope 国内源）：
     ```bash
     bash scripts/setup_cosyvoice_1080ti.sh
     ```
  2. 准备 **1 段 3~10 秒干净干声**（无背景音乐、无混响）放到 `data/voices/`，推荐 **16kHz 单声道 WAV**（`data/voices/default.wav`；也支持 `.mp3/.flac/.m4a`，若旧版 `libsndfile` 不支持直读会自动通过 `ffmpeg` 转码，从 GitHub 下载素材时请点 **Download raw file** 避免误保存成 HTML 网页或 Git LFS 指针）。
     * 同名 `data/voices/default.txt` 可写**原语言准确台词**，`default.json` 或 `voices.json` 可配语气 `instruct` 与语速；**日语切片切勿填中文翻译（可不建 `.txt`），中文干声口语自然度最高；GPT-SoVITS 的 `.ckpt`/`.pth` 权重无需下载**。
     * *合规提示：请仅使用本人或已获明确授权的音频素材进行声音克隆。*
  3. 在宿主机绑定单张 1080 Ti 启动 FP32 语音服务（自动裁切缓存参考音频，复用 `zero_shot`/`instruct2`/`cross_lingual` 说话人特征，支持 **CosyVoice2 原生 `stream=True` 真流式 PCM 输出**；配合机器人端 **WebAudio 连续 PCM 排程 + Agora 60 秒热保持 + Silero VAD 280ms 防吃首字缓冲 + 精简语音 System Prompt**，保持整句语气 100% 连贯同时大幅压低首声延迟，日志实时打印 `[AiChatPlugin LATENCY]`）：
     ```bash
     conda activate cosyvoice
     CUDA_VISIBLE_DEVICES=0 python scripts/local_cosyvoice_server.py --gpu 0
     # 可选低延迟参数：--max-prompt-seconds 6.5 --lead-silence-ms 80 --trail-silence-ms 60
     # 测试无误后可后台常驻：
     # nohup env CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/cosyvoice/bin/python scripts/local_cosyvoice_server.py --gpu 0 > cosyvoice.log 2>&1 &
     ```
  4. 在 `.env` 设置 `AI_TTS_BACKEND=cosyvoice` 或在 **`config.yaml`** 修改 `ai.tts.backend: "cosyvoice"`（容器默认访问 `http://172.17.0.1:9880/v1`，并自动启用 `fallback_to_edge: true` 防止服务未开时冷场）；建议先测通容器连通性：
     ```bash
     sudo ufw allow in on docker0 to any port 9880   # 若开启了 ufw 防火墙
     docker exec oopz-mus python3 -c "import urllib.request; print(urllib.request.urlopen('http://172.17.0.1:9880/health').read().decode())"
     ```

---

## 目录结构

```text
src/oopz_mus/
├── __main__.py                  # CLI 启动入口与优雅退出
├── config.py                    # YAML + 环境变量配置模型
├── models.py                    # Track / Command / QueueMode 核心模型
├── core/
│   ├── plugin.py                # BotPlugin / BotRuntime 插件接口与上下文
│   └── router.py                # 多插件优先级路由（文字 + 语音隔离分发）
├── parser/
│   ├── text_parser.py           # 音乐文字频道指令解析
│   └── voice_parser.py          # 语音唤醒词 + 自然语言指令解析
├── sources/
│   ├── base.py                  # 音源抽象接口
│   ├── bilibili.py              # B站 WBI 搜索 + yt-dlp 下载
│   └── cache.py                 # 磁盘 LRU 音频缓存
├── voice/
│   ├── transport.py             # 扩展 oopz-sdk BrowserVoiceTransport（拉流 + HTML 截图渲染）
│   ├── media_server.py          # 本地回环 HTTP 音频流服务
│   └── assets/agora_bridge.html # 声网推流 + 远端逐人 16kHz PCM 采集桥 + WebAudio 流式 PCM 播放
├── asr/
│   ├── fuzzy.py                 # 中文拼音模糊唤醒匹配与 ASR 纠偏词表替换
│   ├── vad.py                   # Silero ONNX VAD（含 ~280ms pre-roll）+ 自适应能量 VAD 兜底
│   ├── recognizer.py            # 本地 SenseVoice-Small (sherpa-onnx) 识别器
│   └── pipeline.py              # 逐人异步 VAD -> ASR -> 语音指令管线
├── player/
│   ├── queue.py                 # 播放队列状态机
│   └── controller.py            # 播放调度、预加载、音量闪避（Ducking）
├── plugins/
│   ├── music.py                 # 音乐点歌插件（priority=10）
│   ├── ai_chat/                 # 独立 AI 文字对话 + 第二音轨 TTS 插件（priority=50）
│   │   ├── llm.py               # OpenAI 兼容异步客户端（含 SSE 流式）与多轮记忆
│   │   ├── plugin.py            # 文字/语音对话 + /ai prompt/wake/lang/voice/followup/fix/search/model 热管理
│   │   ├── search.py            # 外挂联网热梗/实时资讯检索（Bing 中文 + 萌娘百科 / Bocha / Tavily）
│   │   ├── store.py             # 云端运行时设置持久化（data/ai_settings.json）
│   │   └── tts.py               # CosyVoice2 真流式 PCM / Edge-TTS 多语种合成与自动兜底
│   └── apex/                    # 独立 Apex 战绩档案插件（priority=20）
│       ├── badges.py            # 徽章中文图鉴 + 原版 PNG Base64 渲染 + SVG 兜底
│       ├── client.py            # Apex Legends Status 异步客户端与 TTL 缓存
│       ├── models.py            # 玩家战绩 / 徽章 / 地图 / 猎杀线模型与中文化映射
│       ├── plugin.py            # 打字 & 语音指令入口、绑定校验、卡片发送
│       ├── renderer.py          # 外部 HTML 模板热加载渲染器（默认 UTC+8）
│       ├── store.py             # 本地 Oopz <-> EA UID 绑定持久化存储
│       ├── assets/badges/       # 39 枚游戏原版透明高清徽章 PNG
│       └── templates/           # 默认卡片 HTML/CSS 模板（释放至 data/templates/apex/）
│   └── deadlock/                # 独立 Deadlock 死锁战绩插件（priority=25，免 Key）
│       ├── client.py            # deadlock-api.com 异步客户端（简体中文元数据 + TTL 缓存）
│       ├── models.py            # SteamID3/64 解析、段位/英雄/对局与全服胜率模型
│       ├── plugin.py            # 打字/语音指令与 AI 动作桥接入口
│       ├── renderer.py          # 外部 HTML 模板热加载渲染器（默认 UTC+8）
│       ├── store.py             # 本地 Oopz <-> Steam AccountID 绑定持久化存储
│       └── templates/           # 默认战绩卡与英雄榜模板（释放至 data/templates/deadlock/）
└── bot/
    └── app.py                   # 主应用 OopzMusicBot

scripts/
├── setup_linux.sh               # Linux 一键安装 oopz-mus 宿主机环境
├── download_asr_model.py        # 下载本地 SenseVoice（支持 --fp32）与 Silero VAD 模型
├── setup_cosyvoice_1080ti.sh    # 宿主机 GTX 1080 Ti 安装 CosyVoice 2-0.5B（独立 Python 3.10 环境）
└── local_cosyvoice_server.py    # 宿主机 FP32 CosyVoice2 OpenAI 兼容语音服务（支持 stream=True 真流式 PCM）
```

## 运行单元测试

```bash
# Linux / macOS
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

```powershell
# Windows PowerShell
$env:PYTHONPATH="src"; python -m unittest discover -s tests -v
```

---

## 开源协议与免责声明

* **开源协议**：本项目基于 [MIT License](LICENSE) 开源。
* **非官方项目声明**：OopzVox 为社区开源工具，与 Oopz、Bilibili、EA / Respawn（Apex Legends）、Valve（Deadlock）、Agora 或相关 API 服务提供方无隶属或官方合作关系，请遵守各平台用户协议及合理调用频率。
* **语音克隆合规提示**：使用 CosyVoice2 等本地音色克隆能力时，请确保仅使用本人或已获明确授权的音频素材，严禁用于冒充、欺诈或任何侵权/违法用途。
