# Serve Qwen3.8-27B-FP8 on two Intel Arc Pro B70 GPUs

**English** | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md)

Use Intel LLM Scaler and vLLM on Ubuntu 24.04 to serve one model across two B70 GPUs with tensor parallelism (TP=2) and an OpenAI-compatible API.

| Item | Details |
| --- | --- |
| Repo name | `intel-b70-vllm` |
| Owner | [gino_chen@avalue.com](mailto:gino_chen@avalue.com) |
| GPU | Intel Arc Pro B70 32 GB × 2 |
| Model | [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) · FP8 · TP=2 · 8,192 tokens |

**Choose one deployment method.** For a manual installation, follow sections 1–10. For a repeatable setup with Docker Compose, complete sections 1–4 and jump to the [quick start](#compose). Both methods use the same GPUs and host port 8000.

## Contents

- [1. Recommended configuration](#sec-1)
- [2. Check whether Ubuntu detects the B70](#sec-2)
- [3. Install the Intel B70 GPU driver](#sec-3)
- [4. Install Docker](#sec-4)
- [5. Pull the Intel vLLM image](#sec-5)
- [6. Create and enter the vLLM container](#sec-6)
- [7. Verify GPU access in PyTorch](#sec-7)
- [8. Download or import a model](#sec-8)
- [9. Start vLLM and load the model](#sec-9)
- [10. Test the OpenAI-compatible API](#sec-10)
- [11. Verify FP8 weights and dual-GPU inference](#sec-11)
- [12. Troubleshooting and operations](#sec-12)
- [13. System architecture](#sec-13)
- [Appendix — Docker Compose quick start](#compose)

<a id="sec-1"></a>

## 1. Recommended configuration

| Component | Recommendation |
| --- | --- |
| OS | Ubuntu 24.04.4 LTS Desktop or Server |
| GPUs | Two Intel Arc Pro B70 cards, 32 GB each |
| System RAM | 64 GB or more |
| Free disk space | At least 100 GB for images, weights and cache |
| Driver bundle | Intel Multi-ARC Offline Installer 26.18.8.2 |
| Docker image | `intel/llm-scaler-vllm:0.26.0-b2` |
| Test model | Qwen/Qwen3.8-27B-FP8 in FP8 |
| Local API | `http://127.0.0.1:8000/v1` |

Intel added B70 support in release 1.4 (0.14.0-b8.2.1). This guide pins a specific image tag. Before upgrading, check [Intel releases](https://github.com/intel/llm-scaler/blob/main/Releases.md), the [vLLM setup guide](https://github.com/intel/llm-scaler/blob/main/vllm/README.md) and [Docker Hub](https://hub.docker.com/r/intel/llm-scaler-vllm).

<a id="sec-2"></a>

## 2. Check whether Ubuntu detects the B70

On the Ubuntu host, check the OS release, kernel, PCI devices and GPU device nodes.

```bash
lsb_release -a
uname -r
lspci -nnk | grep -A 3 -Ei 'VGA|Display|3D'
ls -l /dev/dri/
```

Check that both discrete GPUs appear in the PCI list and have corresponding render nodes. If integrated graphics are present, select the two B70s by name in section 7.

<a id="sec-3"></a>

## 3. Install the Intel B70 GPU driver

If `sudo xpu-smi discovery` already lists both B70s, skip to section 4. If only the monitoring utility is missing, you can test XPU access in section 7 before reinstalling drivers.

> [!WARNING]
> Intel specifies a fresh Ubuntu 24.04.3 or 24.04.4 Desktop or Server installation for bundle 26.18.8.2. The installer changes the Linux kernel, GPU firmware, graphics driver and system settings. It also installs Level Zero tests, xpu-smi and benchmarking tools. Back up existing systems and check compatibility first.

### 3.1 Download the Intel installer

```bash
mkdir -p ~/intel-b70
cd ~/intel-b70
wget -O intel-b70-driver.tar.xz \
  'https://cdrdv2.intel.com/v1/dl/getContent/919991/919992?filename=multi-arc-bmg-offline-installer-26.18.8.2-combo.tar.xz'
```

### 3.2 Extract and install the bundle

```bash
tar -xJf intel-b70-driver.tar.xz
cd multi-arc-bmg-offline-installer-*/ && sudo ./installer.sh
```

Once the installer prints the following messages, save your work and run `sudo reboot`.

```text
[INFO] Intel Multi-ARC base platform installation complete.
[INFO] Please reboot the system to apply changes.
```

### 3.3 Verify and monitor the GPU

After rebooting, replace 0 and 1 with the two xpu-smi IDs. Press Ctrl+C to stop monitoring.

```bash
sudo xpu-smi discovery
sudo xpu-smi discovery -d 0
sudo xpu-smi discovery -d 1
sudo watch -n 1 'xpu-smi stats -d 0 && xpu-smi stats -d 1'
```

<a id="sec-4"></a>

## 4. Install Docker

Skip package installation if Docker Engine and Compose v2 are already installed. These commands use the Ubuntu repositories. Docker passes the GPU through `/dev/dri` without the NVIDIA Container Toolkit.

```bash
sudo apt update
sudo apt install -y docker.io docker-compose-v2 curl wget python3
sudo systemctl enable --now docker
sudo docker --version
sudo docker compose version
sudo docker run --rm hello-world
```

For Compose, continue with the [quick start](#compose). Sections 5–9 cover manual deployment.

<a id="sec-5"></a>

## 5. Pull the Intel vLLM image

Intel recommends selecting an explicit version. Run these commands on the host and avoid the `latest` tag.

```bash
sudo docker pull intel/llm-scaler-vllm:0.26.0-b2
sudo docker images
```

<a id="sec-6"></a>

## 6. Create and enter the vLLM container

Docker mounts the host directory `/data/LLM` at `/llm/models` inside the container. The API listens on the host loopback interface only. The container runs without `--privileged`.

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

**Run sections 7–9 inside the container.**

<a id="sec-7"></a>

## 7. Verify GPU access in PyTorch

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

Identify both B70 indices. This example uses 0 and 1. If only one appears, check the host driver and container device mapping before proceeding.

```text
XPU Available: True
GPU Count: 2
GPU 0 : Intel(R) Arc(TM) Pro B70 Graphics
GPU 1 : Intel(R) Arc(TM) Pro B70 Graphics
```

<a id="sec-8"></a>

## 8. Download or import a model

### 8.1 Use the Hugging Face CLI

```bash
hf download Qwen/Qwen3.8-27B-FP8 --local-dir /llm/models/Qwen3.8-27B-FP8
```

If `hf` is unavailable, use Python to download the same model.

```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(repo_id="Qwen/Qwen3.8-27B-FP8", local_dir="/llm/models/Qwen3.8-27B-FP8")
PY
```

Run `ls -lh /llm/models/Qwen3.8-27B-FP8`. Check for `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, all `*.safetensors` shards and their `model.safetensors.index.json` index.

### 8.2 Import an existing model

Copy each complete Hugging Face model into its own directory on the host. The files persist after you remove the container.

```text
/data/LLM/
└── Qwen3.8-27B-FP8/
```

<a id="sec-9"></a>

## 9. Start vLLM and load the model

Assume Level Zero indices 0 and 1. If integrated graphics occupy index 0, use the actual pair, such as 1,2. Run the probe in a fresh Python process and proceed only after both cards pass.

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

| Setting | Purpose |
| --- | --- |
| ZE_AFFINITY_MASK | Select the Level Zero GPU |
| VLLM_WORKER_MULTIPROC_METHOD | Start workers using spawn |
| --served-model-name | Set the model name clients send |
| --host, --port | Set the bind address and port inside the container |
| --dtype | FP16 for non-quantized operations. Quantized weights stay in FP8. |
| --tensor-parallel-size | Split model computation across two GPUs |
| --gpu-memory-utilization | Target 90% of GPU memory for the inference engine |
| --max-model-len | Limit combined input and output tokens per sequence |
| --max-num-batched-tokens | Limit tokens processed per scheduling iteration |
| --max-num-seqs | Limit concurrent sequences per iteration |
| --block-size | Set tokens per KV cache block |
| --enforce-eager | Use eager execution for easier debugging |

Wait for `Application startup complete`. Keep this terminal open and test the API from a second terminal on the host. Ctrl+C stops the manually launched server.

<a id="sec-10"></a>

## 10. Test the OpenAI-compatible API

### 10.1 List available models

```bash
curl -fsS http://127.0.0.1:8000/v1/models
```

The examples use `Qwen3.8-27B-FP8` for manual deployment. For Compose, substitute `Qwen/Qwen3.8-27B-FP8` in both examples, or use the `id` returned by the API.

### 10.2 Send a chat request

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3.8-27B-FP8",
    "messages": [
      {"role": "system", "content": "Answer in English."},
      {"role": "user", "content": "Introduce the Intel Arc Pro B70 graphics card."}
    ],
    "temperature": 0.7,
    "max_tokens": 512,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

### 10.3 Use the OpenAI Python SDK

```bash
sudo apt install -y python3-venv
python3 -m venv ~/vllm-client
source ~/vllm-client/bin/activate
python -m pip install openai
```

Save the code below as `test.py` and run `python test.py`. The local server defaults to unauthenticated access. `EMPTY` is a placeholder for the SDK.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
response = client.chat.completions.create(
    model="Qwen3.8-27B-FP8",
    messages=[{"role": "user", "content": "Give a brief introduction to Taiwan."}],
    temperature=0.7,
    max_tokens=512,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(response.choices[0].message.content)
```

<a id="sec-11"></a>

## 11. Verify FP8 weights and dual-GPU inference

[Intel’s guide](https://github.com/intel/llm-scaler/blob/main/vllm/README.md) lists this checkpoint as offline FP8. vLLM reads the quantization method from the checkpoint. Omit --quantization fp8. Run this check on the Ubuntu host.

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

Look for tensor_parallel_size=2 in the startup log. While sending requests from section 10, monitor both GPUs using section 3. Each card has its own 32 GB budget for weights, KV cache and working memory. If both device tests pass but startup hangs, inspect worker communication errors, shared memory and the image version.

<a id="sec-12"></a>

## 12. Troubleshooting and operations

### 12.1 XPU Available returns False

Run these commands on the host to compare render devices. Verify `--device=/dev/dri` in section 6 and the selected GPU index. See the [Intel FAQ](https://github.com/intel/llm-scaler/blob/main/vllm/FAQ.md).

```bash
sudo xpu-smi discovery
ls -l /dev/dri/
sudo docker exec intel-vllm ls -l /dev/dri/
```

### 12.2 GPU Out of Memory

Check for other GPU workloads first. Replace the three matching options in section 9 with the values below. If the weights alone exceed available VRAM, select a smaller model or a supported quantized version.

```text
--max-model-len 4096
--max-num-seqs 1
--max-num-batched-tokens 4096
```

### 12.3 Allow access from a local network

The default configuration allows local clients only. Before enabling LAN access, restrict client addresses with firewall rules, configure TLS and prepare a strong API key. Docker sets port mappings at creation time. Stop the old service and repeat section 6 with a new container name. Replace `-p 127.0.0.1:8000:8000` with `-p 192.168.1.20:8000:8000` using the actual LAN address of the host. The shorter `-p 8000:8000` binds all interfaces.

In the new container, run the following commands. Append `--api-key "$VLLM_API_KEY"` to the launch command in section 9. Keep the key out of Git.

```bash
read -rsp 'API key ' VLLM_API_KEY
echo
```

Clients can use `http://192.168.1.20:8000/v1` with the header `Authorization: Bearer <key>` on an isolated, trusted test network. For production, route requests through an HTTPS reverse proxy.

### 12.4 Restart after a reboot

```bash
sudo docker start intel-vllm
sudo docker exec -it intel-vllm bash
```

The manual container starts Bash. Run section 9 again after entering the container. For Compose, run `sudo docker compose up -d` from the project root.

<a id="sec-13"></a>

## 13. System architecture

```mermaid
flowchart TD
    A["Open WebUI / Python / Dify / AnythingLLM"] -->|OpenAI API · 8000| B
    subgraph Docker["Docker container"]
        B["Intel LLM Scaler · vLLM"] --> C["PyTorch XPU"]
        C --> D["Level Zero"]
    end
    M["Model weights on host"] -->|Bind mount| B
    D -->|/dev/dri| E["Ubuntu 24.04 · Intel GPU driver"]
    E --> F["B70 0 · 32 GB · TP rank 0"]
    E --> G["B70 1 · 32 GB · TP rank 1"]
```

<a id="compose"></a>

## Appendix — Docker Compose quick start

After sections 1–4, open the directory containing `compose.yaml`. Compose stores weights under `models/` and serves `Qwen/Qwen3.8-27B-FP8` by default. If you only have this guide, expand the instructions below.

<details>
<summary>Create the project files from this guide</summary>

Run this block in an Ubuntu terminal to create a new project. If the directory exists, choose a different parent directory first.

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
    raise SystemExit("MODEL_ID must use organization/model format")
snapshot_download(repo_id=model, local_dir=f"/models/{model}")
B70_FILE
cat > scripts/chat.py <<'B70_FILE'
import json
from urllib.request import Request, urlopen

base = "http://127.0.0.1:8000/v1"
with urlopen(base + "/models", timeout=10) as response:
    model = json.load(response)["data"][0]["id"]
print("Model", model)
payload = {
    "model": model,
    "messages": [{"role": "user", "content": "Briefly introduce Taiwan."}],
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

Run the remaining commands from the project root. The image is pinned to version 0.26.0-b2 from [Intel releases](https://github.com/intel/llm-scaler/blob/main/Releases.md). Create the configuration file on the first run.

**Upgrading from one card** — Run sudo docker compose down first. The cp -n command preserves an existing .env file. Set MODEL_ID=Qwen/Qwen3.8-27B-FP8 and replace GPU_ID with GPU_IDS=0,1. Stop any previous manual container to free port 8000.

```bash
cp -n .env.example .env
sudo docker compose config -q
sudo docker compose pull
sudo docker compose run --rm --entrypoint python vllm /opt/b70/check.py
```

Wait for Both B70 devices passed. If the probe selects integrated graphics, update GPU_IDS in .env and retry. List unfiltered devices with the command below.

```bash
sudo docker compose run --rm --entrypoint env vllm -u ZE_AFFINITY_MASK python -c 'import torch; print([(i, torch.xpu.get_device_name(i)) for i in range(torch.xpu.device_count())])'
```

### Download and start the model

The initial download requires internet access. If you already have the complete Hugging Face model, place its configuration, tokenizer and weights under `models/Qwen/Qwen3.8-27B-FP8/` and skip the download command.

```bash
sudo docker compose run --rm --entrypoint python vllm /opt/b70/download.py
sudo docker compose up -d
sudo docker compose logs -f vllm
```

Wait for `Application startup complete`, then press Ctrl+C to exit the log viewer. The service continues running in the background.

### Test chat

```bash
curl -fsS http://127.0.0.1:8000/v1/models
python3 scripts/chat.py
```

The Python script uses the standard library to discover the model ID and send a chat request. Use the following settings in other clients.

| Setting | Default |
| --- | --- |
| Base URL | http://127.0.0.1:8000/v1 |
| Model | Qwen/Qwen3.8-27B-FP8 |
| API key | Authentication disabled. Enter EMPTY if required by the client. |

The service binds only to the host loopback address. Configure authentication, TLS and firewall rules before enabling remote access.

### Compose operations and troubleshooting

- **GPU selection.** Set GPU_IDS to two distinct indices for TP=2. Run sudo docker compose up -d after changing the configuration.
- **Reduce memory usage.** Set `MAX_MODEL_LEN=4096` and `MAX_NUM_SEQS=1`, then run `sudo docker compose up -d`. Choose a smaller model if the weights still exceed available VRAM.
- **Check XPU access.** Look for `/dev/dri/renderD*` on the host and compare with `sudo docker compose run --rm --entrypoint ls vllm -l /dev/dri`. See the [Intel FAQ](https://github.com/intel/llm-scaler/blob/main/vllm/FAQ.md).
- **Diagnose connection failures.** Run `sudo docker compose ps -a` and `sudo docker compose logs --tail 100 vllm` to check startup progress. Check whether another process uses port 8000.
- **Stop the service.** Run `sudo docker compose down`. The host keeps the `models/` directory. Run `sudo docker compose up -d` to restart.
