# 雙張 Intel Arc Pro B70 部署 Qwen3.8-27B-FP8

[English](README.md) | **繁體中文** | [简体中文](README.zh-CN.md)

在 Ubuntu 24.04 使用 Intel LLM Scaler 和 vLLM，透過張量平行（TP=2）讓兩張 B70 共同執行一個模型，提供 OpenAI 相容 API。

| Item | Details |
| --- | --- |
| Repo name | `intel-b70-vllm` |
| Owner | [gino_chen@avalue.com](mailto:gino_chen@avalue.com) |
| GPU | Intel Arc Pro B70 32 GB × 2 |
| Model | [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) · FP8 · TP=2 · 8,192 tokens |

**選擇部署方式**　第一次安裝可依序閱讀第一至十三節。已有專案檔案和驅動時，可使用 [Docker Compose 快速部署](#compose)。兩種方式共用 GPU 和 8000 埠，請擇一啟動。

## 目錄

- [一、建議安裝環境](#sec-1)
- [二、確認 Ubuntu 是否偵測到 B70](#sec-2)
- [三、安裝 Intel B70 GPU 驅動](#sec-3)
- [四、安裝 Docker](#sec-4)
- [五、下載 Intel 官方 vLLM 映像檔](#sec-5)
- [六、建立與進入 vLLM 容器](#sec-6)
- [七、確認 PyTorch 可以使用 Intel GPU](#sec-7)
- [八、下載或匯入模型](#sec-8)
- [九、啟動 vLLM 載入模型](#sec-9)
- [十、測試 OpenAI 相容 API](#sec-10)
- [十一、驗證雙卡與 FP8 權重](#sec-11)
- [十二、常見問題與故障排除](#sec-12)
- [十三、整體架構](#sec-13)
- [附錄：Docker Compose 快速部署](#compose)

<a id="sec-1"></a>

## 一、建議安裝環境

| 項目 | 建議配置 |
| --- | --- |
| 系統 | Ubuntu 24.04.4 LTS Desktop 或 Server |
| 顯示卡 | 兩張 Intel Arc Pro B70，每張 32 GB |
| 系統記憶體 | 建議 64 GB 以上 |
| 可用磁碟空間 | 建議 100 GB 以上，供映像檔、權重與快取使用 |
| 驅動安裝包 | Intel Multi-ARC Offline Installer 26.18.8.2 |
| Docker 映像 | `intel/llm-scaler-vllm:0.26.0-b2` |
| 測試模型 | Qwen/Qwen3.8-27B-FP8，FP8 |
| 本機 API | `http://127.0.0.1:8000/v1` |

Intel 在 1.4（0.14.0-b8.2.1）加入 B70 支援。本文固定使用指定版本，升級前請查閱 [Intel Releases](https://github.com/intel/llm-scaler/blob/main/Releases.md)、[vLLM 安裝說明](https://github.com/intel/llm-scaler/blob/main/vllm/README.md) 與 [Docker Hub](https://hub.docker.com/r/intel/llm-scaler-vllm)。

<a id="sec-2"></a>

## 二、確認 Ubuntu 是否偵測到 B70

在 Ubuntu 主機執行以下指令，依序確認版本、核心、PCI 裝置與 GPU 節點。

```bash
lsb_release -a
uname -r
lspci -nnk | grep -A 3 -Ei 'VGA|Display|3D'
ls -l /dev/dri/
```

確認兩張獨立顯卡均列在 PCI 清單，且存在兩個對應的 render 節點。若另有內顯，請在第七節依名稱選卡。

<a id="sec-3"></a>

## 三、安裝 Intel B70 GPU 驅動

若 `sudo xpu-smi discovery` 已辨識兩張 B70，可直接前往第四節。若只有 xpu-smi 未安裝，可先用第七節測試 XPU。

> [!WARNING]
> Intel 的 26.18.8.2 離線包指定全新安裝的 Ubuntu 24.04.3 或 24.04.4 Desktop / Server。它會更新 Linux 核心、GPU 韌體、顯示驅動和系統設定，並提供 Level Zero 測試工具、xpu-smi 與效能測試工具。既有主機請先備份並確認版本相容性。

### 3.1 下載官方安裝包

```bash
mkdir -p ~/intel-b70
cd ~/intel-b70
wget -O intel-b70-driver.tar.xz \
  'https://cdrdv2.intel.com/v1/dl/getContent/919991/919992?filename=multi-arc-bmg-offline-installer-26.18.8.2-combo.tar.xz'
```

### 3.2 解壓縮與安裝

```bash
tar -xJf intel-b70-driver.tar.xz
cd multi-arc-bmg-offline-installer-*/ && sudo ./installer.sh
```

確認安裝程式顯示以下訊息後，儲存工作並執行 `sudo reboot`。

```text
[INFO] Intel Multi-ARC base platform installation complete.
[INFO] Please reboot the system to apply changes.
```

### 3.3 驗證與監看 GPU

重新開機後確認兩張卡，將 0、1 換成實際 xpu-smi ID。按 Ctrl+C 結束監看。

```bash
sudo xpu-smi discovery
sudo xpu-smi discovery -d 0
sudo xpu-smi discovery -d 1
sudo watch -n 1 'xpu-smi stats -d 0 && xpu-smi stats -d 1'
```

<a id="sec-4"></a>

## 四、安裝 Docker

已有 Docker Engine 和 Compose v2 可跳過套件安裝。以下使用 Ubuntu 套件庫，藉由 `/dev/dri` 傳入 GPU，無須 NVIDIA Container Toolkit。

```bash
sudo apt update
sudo apt install -y docker.io docker-compose-v2 curl wget python3
sudo systemctl enable --now docker
sudo docker --version
sudo docker compose version
sudo docker run --rm hello-world
```

若選用 [Docker Compose 快速部署](#compose)，現在可直接跳到附錄。第五至九節使用手動 Docker 流程。

<a id="sec-5"></a>

## 五、下載 Intel 官方 vLLM 映像檔

Intel 建議指定確切版本，避免使用 `latest`。在主機執行以下指令。

```bash
sudo docker pull intel/llm-scaler-vllm:0.26.0-b2
sudo docker images
```

<a id="sec-6"></a>

## 六、建立與進入 vLLM 容器

主機的 `/data/LLM` 會掛載到容器的 `/llm/models`。容器只開放本機連線，未啟用 `--privileged`。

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

**第七至九節都在容器內執行。**

<a id="sec-7"></a>

## 七、確認 PyTorch 可以使用 Intel GPU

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

找出兩張 B70 的 XPU 索引。下例為 0 和 1。若只看到一張，請先檢查主機驅動與容器映射。

```text
XPU Available: True
GPU Count: 2
GPU 0 : Intel(R) Arc(TM) Pro B70 Graphics
GPU 1 : Intel(R) Arc(TM) Pro B70 Graphics
```

<a id="sec-8"></a>

## 八、下載或匯入模型

### 8.1 使用 Hugging Face CLI

```bash
hf download Qwen/Qwen3.8-27B-FP8 --local-dir /llm/models/Qwen3.8-27B-FP8
```

若找不到 `hf`，可改用 Python 下載同一份模型。

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(repo_id="Qwen/Qwen3.8-27B-FP8", local_dir="/llm/models/Qwen3.8-27B-FP8")
PY
```

執行 `ls -lh /llm/models/Qwen3.8-27B-FP8`，確認有 `config.json`、`generation_config.json`、`tokenizer.json`、`tokenizer_config.json`、所有 `*.safetensors` 權重分片及對應的 `model.safetensors.index.json`。

### 8.2 使用既有模型

若已下載完整 Hugging Face 模型，直接放入 Ubuntu 主機的對應目錄即可。移除容器後主機仍保留模型。

```text
/data/LLM/
└── Qwen3.8-27B-FP8/
```

<a id="sec-9"></a>

## 九、啟動 vLLM 載入模型

以下假設兩張 B70 的 Level Zero 索引為 0、1。若有內顯，請改用實際索引，例如 1,2。先在新的 Python 程序測試兩張卡。確認兩張都通過後，再執行下一段。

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

| 參數 | 用途 |
| --- | --- |
| ZE_AFFINITY_MASK | 選擇 Level Zero GPU |
| VLLM_WORKER_MULTIPROC_METHOD | 以 spawn 啟動工作程序 |
| --served-model-name | API 使用的模型名稱 |
| --host、--port | 容器內監聽位址與連接埠 |
| --dtype | FP16 用於未量化運算，權重保留 FP8 |
| --tensor-parallel-size | 兩張卡共同分攤模型運算 |
| --gpu-memory-utilization | 設定推論引擎的顯存使用目標比例為 90% |
| --max-model-len | 每個序列的輸入與輸出合計上限 |
| --max-num-batched-tokens | 每次排程處理的 token 數上限 |
| --max-num-seqs | 同時排程的序列數上限 |
| --block-size | 每個 KV 快取區塊的 token 數 |
| --enforce-eager | 使用 eager 模式，方便初次部署與除錯 |

等日誌出現 `Application startup complete` 後，保持終端機執行，另開一個主機終端機測試。按 Ctrl+C 會停止手動啟動的服務。

<a id="sec-10"></a>

## 十、測試 OpenAI 相容 API

### 10.1 查詢模型

```bash
curl -fsS http://127.0.0.1:8000/v1/models
```

以下範例使用手動部署的 `Qwen3.8-27B-FP8`。若採用 Compose，請將兩個範例的模型名稱換成 `Qwen/Qwen3.8-27B-FP8`，或使用查詢結果中的 `id`。

### 10.2 測試中文對話

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3.8-27B-FP8",
    "messages": [
      {"role": "system", "content": "請使用繁體中文回答。"},
      {"role": "user", "content": "請介紹 Intel Arc Pro B70 顯示卡。"}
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

將下列內容存成 `test.py`，再執行 `python test.py`。本機服務預設未開啟驗證，EMPTY 是 SDK 的佔位值。

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
response = client.chat.completions.create(
    model="Qwen3.8-27B-FP8",
    messages=[{"role": "user", "content": "請使用繁體中文介紹台灣。"}],
    temperature=0.7,
    max_tokens=512,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(response.choices[0].message.content)
```

<a id="sec-11"></a>

## 十一、驗證雙卡與 FP8 權重

[Intel 官方文件](https://github.com/intel/llm-scaler/blob/main/vllm/README.md) 將這個模型列為 Offline FP8。vLLM 會從模型設定讀取量化方式，無需再指定 --quantization fp8。可在 Ubuntu 主機執行下列檢查。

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

啟動時檢查日誌的 tensor_parallel_size=2，再於第十節發送請求時用第三節指令觀察兩張卡的顯存與負載。兩張卡各有 32 GB，請分別預留 KV 快取與運算空間。若雙卡檢查成功但啟動卡住，請檢查 worker 通訊錯誤、共享記憶體及映像版本。

<a id="sec-12"></a>

## 十二、常見問題與故障排除

### 12.1 XPU Available 顯示 False

在主機比對兩邊的 render 裝置，檢查第六節的 `--device=/dev/dri`，並確認選取的 GPU 編號存在。另見 [Intel FAQ](https://github.com/intel/llm-scaler/blob/main/vllm/FAQ.md)。

```bash
sudo xpu-smi discovery
ls -l /dev/dri/
sudo docker exec intel-vllm ls -l /dev/dri/
```

### 12.2 GPU Out of Memory

先確認沒有其他推論程序占用顯存，再將第九節的三個同名參數替換為以下設定。若權重已超出可用顯存，請改用較小模型或受支援的量化版本。

```text
--max-model-len 4096
--max-num-seqs 1
--max-num-batched-tokens 4096
```

### 12.3 區域網路存取

預設僅允許本機。若要開放內網，先設定防火牆限制來源、配置 TLS，並準備高強度 API 金鑰。Docker 的連接埠映射在建立時決定，需先停止舊服務，再用第六節指令建立不同名稱的容器。將 `-p 127.0.0.1:8000:8000` 改為 `-p 192.168.1.20:8000:8000`，其中 IP 請換成主機實際內網位址。使用 `-p 8000:8000` 會綁定所有介面。

在新容器內先執行以下指令，然後在第九節啟動指令末尾加上 `--api-key "$VLLM_API_KEY"`。不要將金鑰寫進 Git。

```bash
read -rsp 'API 金鑰 ' VLLM_API_KEY
echo
```

其他電腦使用 `http://192.168.1.20:8000/v1` 並加上 `Authorization: Bearer <金鑰>`。HTTP 僅適合受信任的隔離測試網路，正式使用請透過 HTTPS 反向代理連線。

### 12.4 重新開機後如何啟動

```bash
sudo docker start intel-vllm
sudo docker exec -it intel-vllm bash
```

手動容器的入口是 Bash，進入後請重新執行第九節。使用 Compose 時，在專案根目錄執行 `sudo docker compose up -d` 即可。

<a id="sec-13"></a>

## 十三、整體架構

```mermaid
flowchart TD
    A["Open WebUI / Python / Dify / AnythingLLM"] -->|OpenAI API · 8000| B
    subgraph Docker["Docker 容器"]
        B["Intel LLM Scaler · vLLM"] --> C["PyTorch XPU"]
        C --> D["Level Zero"]
    end
    M["主機上的模型權重"] -->|掛載目錄| B
    D -->|/dev/dri| E["Ubuntu 24.04 · Intel GPU 驅動"]
    E --> F["B70 0 · 32 GB · TP rank 0"]
    E --> G["B70 1 · 32 GB · TP rank 1"]
```

<a id="compose"></a>

## 附錄：Docker Compose 快速部署

完成前四節後，進入含 compose.yaml 的專案目錄。此流程將模型放在專案的 models/ 目錄，API 名稱預設為 Qwen/Qwen3.8-27B-FP8。只有 README 時，請先展開下方說明。

<details>
<summary>只有 README 時，如何建立完整專案？</summary>

在 Ubuntu 終端機執行下列指令，建立新的專案目錄。若同名目錄已存在，請先改用其他目錄名稱。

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
    raise SystemExit("MODEL_ID 請使用 組織/模型名稱 格式")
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
    "messages": [{"role": "user", "content": "請用繁體中文簡短介紹台灣。"}],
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

以下指令均在專案根目錄執行。映像版本固定為 [Intel Releases](https://github.com/intel/llm-scaler/blob/main/Releases.md) 中的 0.26.0-b2。首次執行時建立設定檔。

**從單卡版升級**　先執行 sudo docker compose down。下方 cp -n 會保留已有的 .env，請手動更新 MODEL_ID=Qwen/Qwen3.8-27B-FP8，將 GPU_ID 改為 GPU_IDS=0,1。若用過手動版，先停止舊容器以釋放 8000 埠。

```bash
cp -n .env.example .env
sudo docker compose config -q
sudo docker compose pull
sudo docker compose run --rm --entrypoint python vllm /opt/b70/check.py
```

確認輸出 Both B70 devices passed. 後再下載。若選到內顯，修改 .env 的 GPU_IDS 並重測。以下指令可列出所有 XPU。

```bash
sudo docker compose run --rm --entrypoint env vllm -u ZE_AFFINITY_MASK python -c 'import torch; print([(i, torch.xpu.get_device_name(i)) for i in range(torch.xpu.device_count())])'
```

### 下載並啟動

首次下載 Qwen3.8-27B-FP8 需要網路。若已備妥 Hugging Face 格式的完整模型，可直接放在 models/Qwen/Qwen3.8-27B-FP8/，確認其中包含 config.json、tokenizer 和權重後，跳過下載指令。

```bash
sudo docker compose run --rm --entrypoint python vllm /opt/b70/download.py
sudo docker compose up -d
sudo docker compose logs -f vllm
```

等到日誌出現 Application startup complete，按 Ctrl+C 離開日誌。服務會在背景繼續執行。

### 測試中文對話

```bash
curl -fsS http://127.0.0.1:8000/v1/models
python3 scripts/chat.py
```

Python 範例使用標準函式庫，自動查詢模型名稱並送出對話。其他用戶端可設定以下參數。

| 項目 | 預設值 |
| --- | --- |
| Base URL | http://127.0.0.1:8000/v1 |
| Model | Qwen/Qwen3.8-27B-FP8 |
| API Key | 未啟用驗證，若用戶端必填可填 EMPTY |

服務只綁定主機回環位址。若要提供遠端存取，請先設定驗證、TLS 與防火牆。

### Compose 維護與排錯

- **雙卡設定**　GPU_IDS 需包含兩個不同索引，並與 TP=2 一致。變更設定後執行 sudo docker compose up -d。
- **顯存不足**　將 MAX_MODEL_LEN 降至 4096、MAX_NUM_SEQS 降至 1，再執行 `sudo docker compose up -d`。若權重仍放不下，改用較小模型。
- **找不到 XPU**　確認主機有 /dev/dri/renderD*，再執行 `sudo docker compose run --rm --entrypoint ls vllm -l /dev/dri` 比對裝置。參考 [Intel FAQ](https://github.com/intel/llm-scaler/blob/main/vllm/FAQ.md)。
- **連線失敗**　以 `sudo docker compose ps -a` 和 `sudo docker compose logs --tail 100 vllm` 確認模型是否載入完成，並檢查主機 8000 埠是否被占用。
- **停止服務**　執行 `sudo docker compose down`。主機 models/ 目錄會保留，下次用 `sudo docker compose up -d` 啟動。
