# ZipVoice FastAPI HTTP 服务

这个目录提供了一个基于 FastAPI 的零样本语音克隆服务，复用了 `zipvoice/bin/infer_zipvoice.py` 的核心推理流程。

## 1. HTTP 接口

- 健康检查: `GET /healthz`
- 查看运行配置: `GET /v1/config`
- 语音克隆: `POST /v1/clone`

`/v1/clone` 使用 `multipart/form-data`：

- `prompt_wav`: 参考音频文件（wav）
- `prompt_text`: 参考音频对应文本
- `text`: 要合成的目标文本
- 可选参数（均为 form 字段）:
  - `num_step`
  - `guidance_scale`
  - `speed`
  - `t_shift`
  - `max_duration`
  - `remove_long_sil`

返回值为 `audio/wav` 二进制音频，响应头包含：

- `X-ZipVoice-Elapsed-S`
- `X-ZipVoice-RTF`
- `X-ZipVoice-Wav-Seconds`

## 2. 并发与资源优化

服务内置如下策略：

- 模型与 vocoder 进程内单次加载，避免重复初始化。
- `torch.inference_mode()` 推理，降低显存与开销。
- `ZIPVOICE_MAX_CONCURRENCY` 控制并发推理数，避免内存占用过高。
- `ZIPVOICE_NUM_THREADS` 控制 CPU 线程使用。
- 长文本自动按标点切分并分批处理，减少峰值显存。

## 3. Docker 打包（模型打进镜像）

### 3.1 准备模型目录

先将模型放在仓库内一个明确目录，例如：

- `models/zipvoice/model.pt`
- `models/zipvoice/model.json`
- `models/zipvoice/tokens.txt`

或：

- `models/zipvoice_distill/model.pt`
- `models/zipvoice_distill/model.json`
- `models/zipvoice_distill/tokens.txt`

### 3.2 构建镜像

在仓库根目录执行：

```bash
docker build \
  -f runtime/fastapi_server/Dockerfile \
  --build-arg MODEL_DIR=models/zipvoice_distill \
  --build-arg MODEL_NAME=zipvoice_distill \
  -t zipvoice-fastapi:latest \
  .
```

如果你使用基础模型，把参数改为：

```bash
--build-arg MODEL_DIR=models/zipvoice
--build-arg MODEL_NAME=zipvoice
```

### 3.3 启动容器（CPU）

```bash
docker run --rm -it \
  -p 8000:8000 \
  -e ZIPVOICE_DEVICE=cpu \
  -e ZIPVOICE_MAX_CONCURRENCY=2 \
  -e ZIPVOICE_NUM_THREADS=4 \
  zipvoice-fastapi:latest
```

## 4. 直接启动（非 Docker）

如果不使用 Docker，也可以在本地环境直接运行服务。

### 4.1 安装系统依赖

```bash
# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y ffmpeg libsndfile1 espeak-ng

# macOS
brew install ffmpeg libsndfile espeak
```

### 4.2 安装 Python 依赖

在仓库根目录执行：

```bash
pip install -r requirements.txt
pip install -r runtime/fastapi_server/requirements.fastapi.txt
```

### 4.3 下载模型

从 Hugging Face 下载模型到本地目录，例如 `models/zipvoice_distill`：

```bash
# 安装 huggingface_hub（requirements.txt 已包含）
huggingface-cli download k2-fsa/zipvoice models/zipvoice_distill --local-dir .
```

或手动下载以下文件到 `models/zipvoice_distill/`：

- `model.pt`
- `model.json`
- `tokens.txt`

### 4.4 启动服务

```bash
# 设置环境变量
export PYTHONPATH=$(pwd)
export ZIPVOICE_MODEL_NAME=zipvoice_distill
export ZIPVOICE_MODEL_DIR=models/zipvoice_distill
export ZIPVOICE_DEVICE=cpu          # 有 GPU 可改为 cuda
export ZIPVOICE_MAX_CONCURRENCY=2
export ZIPVOICE_NUM_THREADS=4

# 启动
uvicorn runtime.fastapi_server.app:APP --host 0.0.0.0 --port 8000 --workers 1
```

如果使用基础模型，将 `ZIPVOICE_MODEL_NAME` 改为 `zipvoice`，`ZIPVOICE_MODEL_DIR` 指向对应目录即可。

## 5. 调用示例

### 5.1 curl

```bash
curl -X POST "http://127.0.0.1:8000/v1/clone" \
  -F "prompt_wav=@prompt.wav" \
  -F "prompt_text=I am a prompt." \
  -F "text=I am the target sentence." \
  -F "num_step=8" \
  -F "guidance_scale=3.0" \
  -F "speed=1.0" \
  -F "t_shift=0.5" \
  -F "max_duration=100" \
  -F "remove_long_sil=false" \
  --output result.wav
```

### 5.2 Python (requests)

基础调用：

```python
import requests

url = "http://127.0.0.1:8000/v1/clone"

with open("prompt.wav", "rb") as f:
    resp = requests.post(
        url,
        files={"prompt_wav": ("prompt.wav", f, "audio/wav")},
        data={
            "prompt_text": "I am a prompt.",
            "text": "I am the target sentence.",
            "num_step": 8,
            "guidance_scale": 3.0,
            "speed": 1.0,
            "t_shift": 0.5,
            "max_duration": 100,
            "remove_long_sil": "false",
        },
    )

resp.raise_for_status()

# 响应头中的性能指标
print(f"耗时: {resp.headers['X-ZipVoice-Elapsed-S']}s")
print(f"RTF: {resp.headers['X-ZipVoice-RTF']}")
print(f"音频时长: {resp.headers['X-ZipVoice-Wav-Seconds']}s")

# 保存音频
with open("result.wav", "wb") as f:
    f.write(resp.content)
```

封装为函数：

```python
import requests


def clone_voice(
    server: str,
    prompt_wav_path: str,
    prompt_text: str,
    text: str,
    output_path: str = "result.wav",
    **kwargs,
) -> dict:
    """调用 ZipVoice 语音克隆服务，返回性能指标。

    Args:
        server: 服务地址，如 "http://127.0.0.1:8000"
        prompt_wav_path: 参考音频文件路径
        prompt_text: 参考音频对应文本
        text: 要合成的目标文本
        output_path: 输出音频保存路径
        **kwargs: 可选参数 (num_step, guidance_scale, speed, t_shift,
                  max_duration, remove_long_sil)

    Returns:
        包含 elapsed_s, rtf, wav_seconds 的字典
    """
    with open(prompt_wav_path, "rb") as f:
        resp = requests.post(
            f"{server}/v1/clone",
            files={"prompt_wav": (prompt_wav_path, f, "audio/wav")},
            data={
                "prompt_text": prompt_text,
                "text": text,
                **{k: str(v) for k, v in kwargs.items()},
            },
        )

    resp.raise_for_status()

    with open(output_path, "wb") as f:
        f.write(resp.content)

    return {
        "elapsed_s": float(resp.headers["X-ZipVoice-Elapsed-S"]),
        "rtf": float(resp.headers["X-ZipVoice-RTF"]),
        "wav_seconds": float(resp.headers["X-ZipVoice-Wav-Seconds"]),
    }


# 使用示例
metrics = clone_voice(
    server="http://127.0.0.1:8000",
    prompt_wav_path="prompt.wav",
    prompt_text="I am a prompt.",
    text="I am the target sentence.",
    output_path="result.wav",
    num_step=8,
    guidance_scale=3.0,
    speed=1.0,
)
print(metrics)
```

使用流式写入处理大音频：

```python
import requests

url = "http://127.0.0.1:8000/v1/clone"

with open("prompt.wav", "rb") as f:
    with requests.post(
        url,
        files={"prompt_wav": ("prompt.wav", f, "audio/wav")},
        data={
            "prompt_text": "I am a prompt.",
            "text": "I am a very long target sentence.",
        },
        stream=True,
    ) as resp:
        resp.raise_for_status()
        with open("result.wav", "wb") as out:
            for chunk in resp.iter_content(chunk_size=8192):
                out.write(chunk)
```

## 6. 关键环境变量

- `ZIPVOICE_MODEL_NAME`: `zipvoice` 或 `zipvoice_distill`
- `ZIPVOICE_MODEL_DIR`: 模型目录（Docker 中默认 `/opt/zipvoice_model`）
- `ZIPVOICE_DEVICE`: `cpu`（CPU 镜像建议固定为 `cpu`）
- `ZIPVOICE_MAX_CONCURRENCY`: 并发推理上限
- `ZIPVOICE_NUM_THREADS`: CPU 线程数
- `ZIPVOICE_TRT_ENGINE_PATH`: 可选 TensorRT engine 路径
- `ZIPVOICE_VOCODER_PATH`: 可选本地 vocoder 路径
- `ZIPVOICE_DEFAULT_NUM_STEP`
- `ZIPVOICE_DEFAULT_GUIDANCE_SCALE`
- `ZIPVOICE_DEFAULT_SPEED`
- `ZIPVOICE_DEFAULT_T_SHIFT`
- `ZIPVOICE_DEFAULT_MAX_DURATION`
- `ZIPVOICE_DEFAULT_REMOVE_LONG_SIL`