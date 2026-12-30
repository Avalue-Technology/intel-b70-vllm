# 使用两张 Intel Arc Pro B70 部署 Qwen3.8-27B-FP8

[English](README.md) | [繁體中文](README.zh-TW.md) | **简体中文**

在 Ubuntu 24.04 使用 Intel LLM Scaler 和 vLLM，通过张量并行（TP=2）让两张 B70 共同运行一个模型，提供 OpenAI 兼容 API。

| Item | Details |
| --- | --- |
| Repo name | `intel-b70-vllm` |
| Owner | [gino_chen@avalue.com](mailto:gino_chen@avalue.com) |
| GPU | Intel Arc Pro B70 32 GB × 2 |
| Model | [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) · FP8 · TP=2 · 8,192 tokens |

**选择部署方式**　第一次安装可按顺序阅读第一至十三节。已有项目文件和驱动时，可使用 [Docker Compose 快速部署](#compose)。两种方式共用 GPU 和 8000 端口，请选择其中一种启动。

## 目录

- [一、建议安装环境](#sec-1)
- [二、确认 Ubuntu 是否检测到 B70](#sec-2)
- [三、安装 Intel B70 GPU 驱动](#sec-3)
- [四、安装 Docker](#sec-4)
- [五、下载 Intel 官方 vLLM 镜像](#sec-5)
- [六、创建与进入 vLLM 容器](#sec-6)
- [七、确认 PyTorch 可以使用 Intel GPU](#sec-7)
- [八、下载或导入模型](#sec-8)
- [九、启动 vLLM 加载模型](#sec-9)
- [十、测试 OpenAI 兼容 API](#sec-10)
- [十一、验证双卡与 FP8 权重](#sec-11)
- [十二、常见问题与故障排除](#sec-12)
- [十三、整体架构](#sec-13)
- [附录：Docker Compose 快速部署](#compose)

<a id="sec-1"></a>

## 一、建议安装环境

| 项目 | 建议配置 |
| --- | --- |
| 系统 | Ubuntu 24.04.4 LTS Desktop 或 Server |
| 显卡 | 两张 Intel Arc Pro B70，每张 32 GB |
| 系统内存 | 建议 64 GB 以上 |
| 可用磁盘空间 | 建议 100 GB 以上，供镜像、权重与缓存使用 |
| 驱动安装包 | Intel Multi-ARC Offline Installer 26.18.8.2 |
| Docker 镜像 | `intel/llm-scaler-vllm:0.26.0-b2` |
| 测试模型 | Qwen/Qwen3.8-27B-FP8，FP8 |
| 本机 API | `http://127.0.0.1:8000/v1` |

Intel 在 1.4（0.14.0-b8.2.1）加入 B70 支持。本文固定使用指定版本，升级前请查阅 [Intel Releases](https://github.com/intel/llm-scaler/blob/main/Releases.md)、[vLLM 安装说明](https://github.com/intel/llm-scaler/blob/main/vllm/README.md) 与 [Docker Hub](https://hub.docker.com/r/intel/llm-scaler-vllm)。

<a id="sec-2"></a>

## 二、确认 Ubuntu 是否检测到 B70

在 Ubuntu 主机运行以下命令，按顺序确认版本、内核、PCI 设备与 GPU 节点。

```bash
lsb_release -a
uname -r
lspci -nnk | grep -A 3 -Ei 'VGA|Display|3D'
ls -l /dev/dri/
```

确认两张独立显卡均列在 PCI 清单，且存在两个对应的 render 节点。若另有内显，请在第七节依名称选卡。

<a id="sec-3"></a>

## 三、安装 Intel B70 GPU 驱动

若 `sudo xpu-smi discovery` 已辨识两张 B70，可直接前往第四节。若只有 xpu-smi 未安装，可先用第七节测试 XPU。

> [!WARNING]
> Intel 的 26.18.8.2 脱机包指定全新安装的 Ubuntu 24.04.3 或 24.04.4 Desktop / Server。它会更新 Linux 内核、GPU 固件、显示驱动和系统设置，并提供 Level Zero 测试工具、xpu-smi 与性能测试工具。现有主机请先备份并确认版本兼容性。

### 3.1 下载官方安装包

```bash
mkdir -p ~/intel-b70
cd ~/intel-b70
wget -O intel-b70-driver.tar.xz \
  'https://cdrdv2.intel.com/v1/dl/getContent/919991/919992?filename=multi-arc-bmg-offline-installer-26.18.8.2-combo.tar.xz'
```

### 3.2 解压缩与安装

```bash
tar -xJf intel-b70-driver.tar.xz
cd multi-arc-bmg-offline-installer-*/ && sudo ./installer.sh
```

确认安装程序显示以下消息后，保存工作并运行 `sudo reboot`。

```text
[INFO] Intel Multi-ARC base platform installation complete.
[INFO] Please reboot the system to apply changes.
```

### 3.3 验证与监控 GPU

重启后确认两张卡，将 0、1 换成实际 xpu-smi ID。按 Ctrl+C 结束监控。

```bash
sudo xpu-smi discovery
sudo xpu-smi discovery -d 0
sudo xpu-smi discovery -d 1
sudo watch -n 1 'xpu-smi stats -d 0 && xpu-smi stats -d 1'
```

<a id="sec-4"></a>

## 四、安装 Docker

已有 Docker Engine 和 Compose v2 可跳过软件包安装。以下使用 Ubuntu 软件包库，借由 `/dev/dri` 传入 GPU，无须 NVIDIA Container Toolkit。

```bash
sudo apt update
sudo apt install -y docker.io docker-compose-v2 curl wget python3
sudo systemctl enable --now docker
sudo docker --version
sudo docker compose version
sudo docker run --rm hello-world
```

若选用 [Docker Compose 快速部署](#compose)，现在可直接跳到附录。第五至九节使用手动 Docker 流程。

<a id="sec-5"></a>

## 五、下载 Intel 官方 vLLM 镜像

Intel 建议指定确切版本，避免使用 `latest`。在主机运行以下命令。

```bash
sudo docker pull intel/llm-scaler-vllm:0.26.0-b2
sudo docker images
```

<a id="sec-6"></a>

## 六、创建与进入 vLLM 容器

主机的 `/data/LLM` 会挂载到容器的 `/llm/models`。容器只开放本机连接，未激活 `--privileged`。

```bash
sudo mkdir -p /data/LLM
sudo docker run -td \
  --name intel-vllm \
  --device=/dev/dri \
  --shm-size=32g \
  -p 127.0.0.1:8000:8000 \
  -v /data/LLM:/llm/models \
  -e HF_HOME=/llm/models/huggingface \
  -e no_proxy=localhost,127.0.0.1 \
  --entrypoint /bin/bash \
  intel/llm-scaler-vllm:0.26.0-b2
sudo docker ps
sudo docker exec -it intel-vllm bash
```

**第七至九节都在容器内运行。**

<a id="sec-7"></a>

## 七、确认 PyTorch 可以使用 Intel GPU

```bash
unset ZE_AFFINITY_MASK
python - <<'PY'
import torch
print("PyTorch Version:", torch.__version__)
print("XPU Available:", torch.xpu.is_available())
print("GPU Count:", torch.xpu.device_count())
for i in range(torch.xpu.device_count()):
    print("GPU", i, ":", torch.xpu.get_device_name(i))
PY
vllm --version
```

找出两张 B70 的 XPU 索引。下例为 0 和 1。若只看到一张，请先检查主机驱动与容器映射。

```text
XPU Available: True
GPU Count: 2
GPU 0 : Intel(R) Arc(TM) Pro B70 Graphics
GPU 1 : Intel(R) Arc(TM) Pro B70 Graphics
```

<a id="sec-8"></a>

## 八、下载或导入模型

### 8.1 使用 Hugging Face CLI

```bash
hf download Qwen/Qwen3.8-27B-FP8 --local-dir /llm/models/Qwen3.8-27B-FP8
```

若找不到 `hf`，可改用 Python 下载同一份模型。

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(repo_id="Qwen/Qwen3.8-27B-FP8", local_dir="/llm/models/Qwen3.8-27B-FP8")
PY
```

运行 `ls -lh /llm/models/Qwen3.8-27B-FP8`，确认有 `config.json`、`generation_config.json`、`tokenizer.json`、`tokenizer_config.json`、所有 `*.safetensors` 权重分片及对应的 `model.safetensors.index.json`。

### 8.2 使用现有模型

若已下载完整 Hugging Face 模型，直接放入 Ubuntu 主机的对应目录即可。移除容器后主机仍保留模型。

```text
/data/LLM/
└── Qwen3.8-27B-FP8/
```

<a id="sec-9"></a>

## 九、启动 vLLM 加载模型

以下假设两张 B70 的 Level Zero 索引为 0、1。若有内显，请改用实际索引，例如 1,2。先在新的 Python 进程测试两张卡。确认两张都通过后，再运行下一段。

```bash
export ZE_AFFINITY_MASK=0,1
python - <<'PY'
import torch

if not torch.xpu.is_available():
    raise SystemExit("No XPU detected. Check the host driver and /dev/dri.")
count = torch.xpu.device_count()
print("GPU Count:", count)
for i in range(count):
    name = torch.xpu.get_device_name(i)
    print(f"GPU {i}: {name}")
    if "B70" not in name.upper():
        raise SystemExit("Check GPU_IDS. Expected two Intel Arc Pro B70 devices.")
    if torch.arange(3, device=f"xpu:{i}").sum().item() != 3:
        raise SystemExit(f"XPU {i} failed the compute test.")
if count != 2:
    raise SystemExit("Expected exactly two visible GPUs. Check GPU_IDS.")
print("Both B70 devices passed.")
PY
```

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn
vllm serve /llm/models/Qwen3.8-27B-FP8 \
  --served-model-name Qwen3.8-27B-FP8 \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype float16 \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 8192 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 4 \
  --block-size 64 \
  --enforce-eager
```

| 参数 | 用途 |
| --- | --- |
| ZE_AFFINITY_MASK | 选择 Level Zero GPU |
| VLLM_WORKER_MULTIPROC_METHOD | 以 spawn 启动工作进程 |
| --served-model-name | API 使用的模型名称 |
| --host、--port | 容器内监听地址与端口 |
| --dtype | FP16 用于未量化运算，权重保留 FP8 |
| --tensor-parallel-size | 两张卡共同分摊模型运算 |
| --gpu-memory-utilization | 设置推论引擎的显存使用目标比例为 90% |
| --max-model-len | 每个串行的输入与输出合计上限 |
| --max-num-batched-tokens | 每次调度处理的 token 数上限 |
| --max-num-seqs | 同时调度的串行数上限 |
| --block-size | 每个 KV 缓存区块的 token 数 |
| --enforce-eager | 使用 eager 模式，方便初次部署与调试 |

等日志出现 `Application startup complete` 后，保持终端运行，另开一个主机终端测试。按 Ctrl+C 会停止手动启动的服务。

<a id="sec-10"></a>

## 十、测试 OpenAI 兼容 API

### 10.1 查询模型

```bash
curl -fsS http://127.0.0.1:8000/v1/models
```

以下范例使用手动部署的 `Qwen3.8-27B-FP8`。若采用 Compose，请将两个范例的模型名称换成 `Qwen/Qwen3.8-27B-FP8`，或使用查找结果中的 `id`。

### 10.2 测试中文对话

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3.8-27B-FP8",
    "messages": [
      {"role": "system", "content": "请使用简体中文回答。"},
      {"role": "user", "content": "请介绍 Intel Arc Pro B70 显卡。"}
    ],
    "temperature": 0.7,
    "max_tokens": 512,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

### 10.3 使用 Python OpenAI SDK

```bash
sudo apt install -y python3-venv
python3 -m venv ~/vllm-client
source ~/vllm-client/bin/activate
python -m pip install openai
```

将下列内容存成 `test.py`，再运行 `python test.py`。本机服务默认未打开验证，EMPTY 是 SDK 的占位值。

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
response = client.chat.completions.create(
    model="Qwen3.8-27B-FP8",
    messages=[{"role": "user", "content": "请使用简体中文介绍台湾。"}],
    temperature=0.7,
    max_tokens=512,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(response.choices[0].message.content)
```

<a id="sec-11"></a>

## 十一、验证双卡与 FP8 权重

[Intel 官方文档](https://github.com/intel/llm-scaler/blob/main/vllm/README.md) 将这个模型列为 Offline FP8。vLLM 会从模型设置读取量化方式，无需再指定 --quantization fp8。可在 Ubuntu 主机运行下列检查。

```bash
python3 - <<'PY'
from pathlib import Path
import json
for root in ("/data/LLM", "models/Qwen"):
    path = Path(root) / "Qwen3.8-27B-FP8/config.json"
    if path.exists():
        method = json.loads(path.read_text()).get("quantization_config", {}).get("quant_method")
        print(path, method)
        if method != "fp8":
            raise SystemExit("Expected FP8 weights.")
        break
else:
    raise SystemExit("Check the model directory and working directory.")
PY
```

启动时检查日志的 tensor_parallel_size=2，再于第十节发送请求时用第三节命令观察两张卡的显存与负载。两张卡各有 32 GB，请分别预留 KV 缓存与运算空间。若双卡检查成功但启动卡住，请检查 worker 通信错误、共享内存及镜像版本。

<a id="sec-12"></a>

## 十二、常见问题与故障排除

### 12.1 XPU Available 显示 False

在主机比对两边的 render 设备，检查第六节的 `--device=/dev/dri`，并确认选取的 GPU 编号存在。另见 [Intel FAQ](https://github.com/intel/llm-scaler/blob/main/vllm/FAQ.md)。

```bash
sudo xpu-smi discovery
ls -l /dev/dri/
sudo docker exec intel-vllm ls -l /dev/dri/
```

### 12.2 GPU Out of Memory

先确认没有其他推论进程占用显存，再将第九节的三个同名参数替换为以下设置。若权重已超出可用显存，请改用较小模型或受支持的量化版本。

```text
--max-model-len 4096
--max-num-seqs 1
--max-num-batched-tokens 4096
```

### 12.3 局域网访问

默认仅允许本机。若要开放内网，先设置防火墙限制来源、配置 TLS，并准备高强度 API 密钥。Docker 的端口映射在创建时决定，需先停止旧服务，再用第六节命令创建不同名称的容器。将 `-p 127.0.0.1:8000:8000` 改为 `-p 192.168.1.20:8000:8000`，其中 IP 请换成主机实际内网地址。使用 `-p 8000:8000` 会绑定所有接口。

在新容器内先运行以下命令，然后在第九节启动命令末尾加上 `--api-key "$VLLM_API_KEY"`。不要将密钥写进 Git。

```bash
read -rsp 'API 密钥 ' VLLM_API_KEY
echo
```

其他电脑使用 `http://192.168.1.20:8000/v1` 并加上 `Authorization: Bearer <密钥>`。HTTP 仅适合受信任的隔离测试网络，正式使用请通过 HTTPS 反向代理连接。

### 12.4 重启后如何启动

```bash
sudo docker start intel-vllm
sudo docker exec -it intel-vllm bash
```

手动容器的入口是 Bash，进入后请重新运行第九节。使用 Compose 时，在项目根目录运行 `sudo docker compose up -d` 即可。

<a id="sec-13"></a>

## 十三、整体架构

```mermaid
flowchart TD
    A["Open WebUI / Python / Dify / AnythingLLM"] -->|OpenAI API · 8000| B
    subgraph Docker["Docker 容器"]
        B["Intel LLM Scaler · vLLM"] --> C["PyTorch XPU"]
        C --> D["Level Zero"]
    end
    M["主机上的模型权重"] -->|挂载目录| B
    D -->|/dev/dri| E["Ubuntu 24.04 · Intel GPU 驱动"]
    E --> F["B70 0 · 32 GB · TP rank 0"]
    E --> G["B70 1 · 32 GB · TP rank 1"]
```

<a id="compose"></a>

## 附录：Docker Compose 快速部署

完成前四节后，进入含 compose.yaml 的项目目录。此流程将模型放在项目的 models/ 目录，API 名称默认为 Qwen/Qwen3.8-27B-FP8。只有 README 时，请先展开下方说明。

<details>
<summary>只有 README 时，如何创建完整项目？</summary>

在 Ubuntu 终端运行下列命令，创建新的项目目录。若同名目录已存在，请先改用其他目录名称。

```bash
mkdir intel-b70-vllm && (
cd intel-b70-vllm || exit 1
mkdir scripts
cat > compose.yaml <<'B70_FILE'
services:
  vllm:
    image: intel/llm-scaler-vllm:${IMAGE_TAG:-0.26.0-b2}
    devices:
      - /dev/dri:/dev/dri
    shm_size: 32gb
    ports:
      - "127.0.0.1:8000:8000"
    volumes:
      - ./models:/models
      - ./scripts:/opt/b70:ro
    environment:
      HF_HOME: /models/.cache
      MODEL_ID: ${MODEL_ID:-Qwen/Qwen3.8-27B-FP8}
      ZE_AFFINITY_MASK: "${GPU_IDS:-0,1}"
      VLLM_WORKER_MULTIPROC_METHOD: spawn
    entrypoint: ["vllm", "serve"]
    command:
      - /models/${MODEL_ID:-Qwen/Qwen3.8-27B-FP8}
      - --served-model-name
      - ${MODEL_ID:-Qwen/Qwen3.8-27B-FP8}
      - --host=0.0.0.0
      - --port=8000
      - --dtype=float16
      - --tensor-parallel-size=2
      - --max-num-batched-tokens=8192
      - --gpu-memory-utilization=0.90
      - --max-model-len=${MAX_MODEL_LEN:-8192}
      - --max-num-seqs=${MAX_NUM_SEQS:-4}
      - --block-size=64
      - --enforce-eager
B70_FILE
cat > .env.example <<'B70_FILE'
IMAGE_TAG=0.26.0-b2
MODEL_ID=Qwen/Qwen3.8-27B-FP8
GPU_IDS=0,1
MAX_MODEL_LEN=8192
MAX_NUM_SEQS=4
B70_FILE
cat > .gitignore <<'B70_FILE'
.env
.env.*
!.env.example
models/
*.safetensors
*.gguf
*.bin
*.log
__pycache__/
.venv/
B70_FILE
cat > scripts/check.py <<'B70_FILE'
import torch

if not torch.xpu.is_available():
    raise SystemExit("No XPU detected. Check the host driver and /dev/dri.")
count = torch.xpu.device_count()
print("GPU Count:", count)
for i in range(count):
    name = torch.xpu.get_device_name(i)
    print(f"GPU {i}: {name}")
    if "B70" not in name.upper():
        raise SystemExit("Check GPU_IDS. Expected two Intel Arc Pro B70 devices.")
    if torch.arange(3, device=f"xpu:{i}").sum().item() != 3:
        raise SystemExit(f"XPU {i} failed the compute test.")
if count != 2:
    raise SystemExit("Expected exactly two visible GPUs. Check GPU_IDS.")
print("Both B70 devices passed.")
B70_FILE
cat > scripts/download.py <<'B70_FILE'
import os
import re

from huggingface_hub import snapshot_download

model = os.environ["MODEL_ID"]
if not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", model):
    raise SystemExit("MODEL_ID 请使用 组织/模型名称 格式")
snapshot_download(repo_id=model, local_dir=f"/models/{model}")
B70_FILE
cat > scripts/chat.py <<'B70_FILE'
import json
from urllib.request import Request, urlopen

base = "http://127.0.0.1:8000/v1"
with urlopen(base + "/models", timeout=10) as response:
    model = json.load(response)["data"][0]["id"]
print("模型", model)
payload = {
    "model": model,
    "messages": [{"role": "user", "content": "请用简体中文简短介绍台湾。"}],
    "max_tokens": 256,
    "chat_template_kwargs": {"enable_thinking": False},
}
request = Request(base + "/chat/completions", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
with urlopen(request, timeout=180) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
B70_FILE
)
cd intel-b70-vllm
```

</details>

以下命令均在项目根目录运行。镜像版本固定为 [Intel Releases](https://github.com/intel/llm-scaler/blob/main/Releases.md) 中的 0.26.0-b2。首次运行时创建配置文件。

**从单卡版升级**　先运行 sudo docker compose down。下方 cp -n 会保留已有的 .env，请手动更新 MODEL_ID=Qwen/Qwen3.8-27B-FP8，将 GPU_ID 改为 GPU_IDS=0,1。若用过手动版，先停止旧容器以释放 8000 端口。

```bash
cp -n .env.example .env
sudo docker compose config -q
sudo docker compose pull
sudo docker compose run --rm --entrypoint python vllm /opt/b70/check.py
```

确认输出 Both B70 devices passed. 后再下载。若选到内显，修改 .env 的 GPU_IDS 并重测。以下命令可列出所有 XPU。

```bash
sudo docker compose run --rm --entrypoint env vllm -u ZE_AFFINITY_MASK python -c 'import torch; print([(i, torch.xpu.get_device_name(i)) for i in range(torch.xpu.device_count())])'
```

### 下载并启动

首次下载 Qwen3.8-27B-FP8 需要网络。若已备妥 Hugging Face 格式的完整模型，可直接放在 models/Qwen/Qwen3.8-27B-FP8/，确认其中包含 config.json、tokenizer 和权重后，跳过下载命令。

```bash
sudo docker compose run --rm --entrypoint python vllm /opt/b70/download.py
sudo docker compose up -d
sudo docker compose logs -f vllm
```

等到日志出现 Application startup complete，按 Ctrl+C 离开日志。服务会在背景继续运行。

### 测试中文对话

```bash
curl -fsS http://127.0.0.1:8000/v1/models
python3 scripts/chat.py
```

Python 范例使用标准函数库，自动查询模型名称并送出对话。其他用户端可设置以下参数。

| 项目 | 默认值 |
| --- | --- |
| Base URL | http://127.0.0.1:8000/v1 |
| Model | Qwen/Qwen3.8-27B-FP8 |
| API Key | 未激活验证，若用户端必填可填 EMPTY |

服务只绑定主机回环地址。若要提供远程访问，请先设置验证、TLS 与防火墙。

### Compose 维护与排错

- **双卡设置**　GPU_IDS 需包含两个不同索引，并与 TP=2 一致。变更设置后运行 sudo docker compose up -d。
- **显存不足**　将 MAX_MODEL_LEN 降至 4096、MAX_NUM_SEQS 降至 1，再运行 `sudo docker compose up -d`。若权重仍放不下，改用较小模型。
- **找不到 XPU**　确认主机有 /dev/dri/renderD*，再运行 `sudo docker compose run --rm --entrypoint ls vllm -l /dev/dri` 比对设备。参考 [Intel FAQ](https://github.com/intel/llm-scaler/blob/main/vllm/FAQ.md)。
- **连接失败**　以 `sudo docker compose ps -a` 和 `sudo docker compose logs --tail 100 vllm` 确认模型是否加载完成，并检查主机 8000 端口是否被占用。
- **停止服务**　运行 `sudo docker compose down`。主机 models/ 目录会保留，下次用 `sudo docker compose up -d` 启动。
