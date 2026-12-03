# Tree-DFlash2 补丁和 GB10 镜像使用指南

## 应用 vLLM 补丁

完整补丁的基线是 vLLM `4ba787ec9959e566d3b587a796dff07673324da5`。
若已检出 `0.33.0-TensorFold-freetoken`，直接使用该分支源码。
将补丁移植到同一基线时，从本分支取得补丁绝对路径，再在干净检出中执行。

```bash
git switch -c my-vllm-tensorfold 4ba787ec9959e566d3b587a796dff07673324da5
git apply --index --check /path/to/vllm-0.33.0-tensorfold-freetoken.patch
git apply --index /path/to/vllm-0.33.0-tensorfold-freetoken.patch
test "$(git write-tree)" = 9ed7a710ec76d4f6f45423f4877d6f99d3915327
```

| 补丁 | 使用条件 | SHA256 |
| --- | --- | --- |
| [vLLM 完整补丁](../../../../docker/tensorfold-freetoken/patches/vllm-0.33.0-tensorfold-freetoken.patch) | 基于干净的 `4ba787ec99`，合入全部技术点 | `c3ebdbc9f64f760ed0492dbdca20adb3a14581595ad75adcf0e8035adfb9368c` |
| [编译 prefill 增量](../../../../docker/tensorfold-freetoken/patches/vllm-compiled-prefill.patch) | 已有组合树 `de1f7b4b9d33a5125ea131c69c6dc13d99d8436b` 到 `4dcf0872a8c0492280a52384095569f5f4871c51` | `4c6756b69a20ddc2828089ac8cfd650bab9cc73c5e10170fc840aa75d18e7935` |
| [多请求 Graph 分桶增量](../../../../docker/tensorfold-freetoken/patches/vllm-multi-request-graph-buckets.patch) | 已有编译 prefill 树 `4dcf0872a8c0492280a52384095569f5f4871c51` 到最终树 `9ed7a710ec76d4f6f45423f4877d6f99d3915327` | `b4714418cf08ecec4d6bbcabadb5514584a8698a0b8337f9ece228760815736d` |

增量补丁用于升级表中的对应源码树。应用完整补丁即可得到截止本次归档的全部改动。

## TensorFold 0.6.0 依赖

GB10 实测使用带设备草稿 Graph 和 GDN 目标槽位写入的 TensorFold wheel，
文件名为 `tensorfold-0.6.0-py3-none-any.whl`，SHA256 为
`68f8c24002d3efbb1345462e7b7a3df2a462a2d0e06f5ca54ad0ff330ca3cbef`。
Dockerfile 从锁定发布包解包此 wheel。

核对或重新构建 TensorFold 源码时，在 `c4646171139ee8a3c38103eaa1699dad226ec12b`
的独立工作树根目录内按顺序应用下面两个补丁。补丁路径以 wheel 内的
`tensorfold/` 为根，源码布局需要 `--directory=src`。

```bash
patch_dir=/absolute/path/to/vllm/docker/tensorfold-freetoken/patches
git apply --check --directory=src "$patch_dir/tensorfold-draft-device-graph.patch"
git apply --directory=src "$patch_dir/tensorfold-draft-device-graph.patch"
git apply --check --directory=src "$patch_dir/tensorfold-gdn-replay-destination.patch"
git apply --directory=src "$patch_dir/tensorfold-gdn-replay-destination.patch"
uv build --wheel
```

补丁已在上述源码提交上通过顺序应用检查。重新打包的 wheel 字节可能受构建工具影响，
镜像复现实验使用下节的已锁定发布包。
[设备草稿 Graph 补丁](../../../../docker/tensorfold-freetoken/patches/tensorfold-draft-device-graph.patch) ·
[GDN 目标槽位回放补丁](../../../../docker/tensorfold-freetoken/patches/tensorfold-gdn-replay-destination.patch)

## 构建 GB10 / Thor A1 256K 统一镜像

`docker/tensorfold-freetoken/Dockerfile` 的默认目标 `arm64-a1-256k` 产出一个
`linux/arm64` 镜像。入口读取容器可见 CUDA 设备的 compute capability，设置 JIT 架构与缓存
目录，然后启动 vLLM。无可见 GPU、架构不受支持或同时可见两种架构时，服务启动会退出。

| 容器可见 GPU | JIT 架构 | 默认容器缓存目录 | 内核选择 |
| --- | --- | --- | --- |
| GB10 SM121 | `12.1` | `/root/.cache/tensorfold/sm121/.cache` | GB10 A1 路径 |
| T5000 / Thor SM110 | `11.0` | `/root/.cache/tensorfold/sm110/.cache` | Thor A1 路径，满足形状和 dtype 条件时启用 SM110 常规 FP8 prefill |

两种 GPU 共用 `gb10-auto` A1 预设。默认参数为 262144 上下文、Tree-DFlash2 K=15、
FP8 KV、FP32 SSM、并发上限 8、显存利用率 0.75、分块 prefill 和关闭前缀缓存。
预设同时启用批次候选预算、多请求 GPU 状态提交、C8 和通用 Graph 分桶、长前缀 Graph
及 C1 独占策略。Graph 重放由实际批次形状和路由决定。

在 Linux ARM64 构建机上执行。命令使用 Docker BuildKit 命名上下文和本机已有的锁定基镜像。
从 vLLM 仓库内运行，将 `bundle` 指向共享工作区
`artifacts/20261125-gb10-tree-dflash2-auto/release-v2/build-context.tar.gz` 的副本。
主模型和草稿模型在启动服务时挂载。 [Dockerfile](../../../../docker/tensorfold-freetoken/Dockerfile)

```bash
set -eu
repo=$(git rev-parse --show-toplevel)
bundle=/absolute/path/to/build-context.tar.gz
context=$(mktemp -d)
recipe="$repo/docker/tensorfold-freetoken"
image=vllm-tensorfold:0.33.0-arm64-a1-256k
printf '%s  %s\n' 78943ec63c3dbb1920f222fcee860eddf74148ec36818ba3cb0e391e9c84431e "$bundle" |
    sha256sum -c -
tar -xzf "$bundle" -C "$context"
test "$(docker image inspect -f '{{.Id}} {{.Architecture}}' vllm/vllm-openai:v0.33.0)" = \
    'sha256:a0dfdeea1d42d4201c82d9bb44f2f4bb1ac2ef5aea196e9e0d1007a2834d2f70 arm64'
docker buildx build --load --platform linux/arm64 --pull=false --network=none \
    --target arm64-a1-256k \
    --build-context "gb10-release=$context/build-context" \
    -f "$recipe/Dockerfile" -t "$image" "$recipe"
docker run --rm --pull never --network none "$image" --print-config
```

复现历史 GB10 配方时，把构建目标改为 `gb10-auto-a1-256k`，并使用
`vllm-tensorfold:0.33.0-gb10-auto-a1-256k` 标签。该目标保留历史入口和
`/root/.cache` 缓存挂载方式。历史性能和逐 token 回执以各自的镜像身份为准。

### 将同一次构建交付给两台机器

使用已有镜像仓库时，推送一次构建机上的镜像，记录 `docker push` 返回的 manifest
digest。两台机器均用相同的 `仓库地址@sha256:...` 拉取和启动。构建机上的 Docker
配置 ID 与分发使用的 OCI manifest digest 分别记录。

离线交付可在构建机上用 Skopeo 导出一次 OCI 包。下面的命令在一个空目录内执行，
要求本机已加载 `vllm-tensorfold:0.33.0-arm64-a1-256k`。

```bash
set -euo pipefail
image=vllm-tensorfold:0.33.0-arm64-a1-256k
version=0.33.0-arm64-a1-256k
archive="vllm-tensorfold-$version.oci.tar"
layout=$(mktemp -d)
skopeo copy "docker-daemon:$image" "oci:$layout:$version"
skopeo inspect --raw "oci:$layout:$version" | sha256sum
tar -cf "$archive" -C "$layout" index.json oci-layout blobs
sha256sum "$archive" > archive.sha256
```

将包和 `archive.sha256` 一起复制。T5000 上已验证 Docker 29 的 containerd 镜像存储
可以直接导入 OCI 包。导入后以 `docker load` 报告的本地引用为准，
需要时执行 `docker tag <导入后的引用> vllm-tensorfold:0.33.0-arm64-a1-256k`。
构建机可直接使用已加载的构建产物。

```bash
sha256sum -c archive.sha256
docker load --input vllm-tensorfold-0.33.0-arm64-a1-256k.oci.tar
```

2026-11-27 的实机分流验收使用 OCI manifest
`sha256:833b060d63357c9893d573438408171a09aee5a1fe509cd36ab0b4c7b0173c49`。
GB10 上的构建配置 ID 为
`sha256:4e95d324bfc5f1ba5c2eea4f60fb27191783b2659eb189e2699e054b7018cb60`。
两台主机分别返回 `sm121` 和 `sm110`。这次验收使用无权重 GPU 探测。

## 在 GB10 或 T5000 上启动

先按主机选择以下一组变量。示例路径对应已使用过的 Qwen3.8-27B-NVFP4 与 DFlash2
权重。选择空闲 GPU 和宿主机端口，并使用单独的可写缓存目录。

**GB10**

```bash
gpu_args=(--gpus device=0)
model_dir=/data/models/RadixArk-Qwen3.8-27B-NVFP4
draft_dir=/data/models/Qwen3.8-27B-DFlash2
cache_dir="$HOME/.cache/qwen38-arm64-a1-256k"
```

**T5000 / Thor**

```bash
gpu_args=(--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all \
    -e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
model_dir=/home/sd1/vllm-qwen38-thor-auto-a1-256k-20261125/model
draft_dir=/home/sd1/tf-thor-2319-20261123.oRHlZc/nvfp4-preflight/drafter
cache_dir="$HOME/.cache/qwen38-arm64-a1-256k"
```

在同一个 Bash 会话中先检查选路，再启动模型。离线导入或从镜像仓库拉取后，
可把 `image` 换成对应的本地标签或 digest 引用。

```bash
set -euo pipefail
image=vllm-tensorfold:0.33.0-arm64-a1-256k
name=qwen38-arm64-a1-256k
test -f "$model_dir/config.json"
test -f "$draft_dir/model.safetensors"
mkdir -p "$cache_dir"

docker run --rm --pull never --network none "${gpu_args[@]}" \
    "$image" --print-gpu-config

docker run -d --init --pull never --name "$name" \
    "${gpu_args[@]}" --ipc=host -p 127.0.0.1:18049:8000 \
    -e PROMETHEUS_MULTIPROC_DIR=/tmp/vllm-graph-metrics \
    --tmpfs /tmp/vllm-graph-metrics:rw,mode=1777 \
    --mount "type=bind,src=$model_dir,dst=/model,readonly" \
    --mount "type=bind,src=$draft_dir,dst=/drafter,readonly" \
    --mount "type=bind,src=$cache_dir,dst=/root/.cache/tensorfold" "$image"
```

`--print-config` 可在无 GPU 容器中查看默认预设。`--print-gpu-config` 可在挂载权重前
验证 GPU 选路。正常启动时日志包含 `TREE_DFLASH2_GPU`。为当前镜像准备
历史 FlashInfer tactic 时，将对应设备的 `flashinfer/autotune/v2` 放入宿主机缓存的
`sm121/.cache` 或 `sm110/.cache` 下。`TREE_DFLASH2_CACHE_ROOT` 可覆盖容器缓存根目录，
挂载目的路径需同步修改。

## Star Edge 优化与回滚

统一镜像的 `arm64-a1-256k` 目标使用锁定的 A1 发布包。该包已经包含 GB10 自动路由，
并在 `gb10-auto` 预设中设定 8,192 token 的阈值。请求从入队起一直没有并发同伴，
且达到阈值时，使用固定 C1 参考成本曲线。出现同伴后，即使剩下单条请求，
也继续使用在线成本曲线。

| 优化 | 源码补丁与镜像来源 |
| --- | --- |
| GB10 自动路由 | [原始补丁](../../../../docker/tensorfold-freetoken/patches/auto-routing.patch) · [vLLM 源码适配](../../../../docker/tensorfold-freetoken/patches/gb10-auto-routing-vllm-0.33.0.patch)。镜像直接使用 A1 发布包内的实现。 |
| Thor FP8 prefill | [构建补丁](../../../../docker/tensorfold-freetoken/patches/vllm-thor-fp8-prefill.patch)。用于 SM110、FP8 Q、per-tensor FP8 KV、head dim 256、每 KV 头对应 6 个 Q 头、query 长度至少 32 的普通 Triton attention。 |
| Thor W4A4 验树 | [构建补丁](../../../../docker/tensorfold-freetoken/patches/thor-w4a4-tree-verify.patch)。在 SM110 的 Qwen3.8 ModelOpt NVFP4 原生验树上替换 gate、up、down 的 MLP 投影。 |

统一镜像的安装脚本核对两份 Thor 补丁应用前后的源码 SHA-256，并更新镜像内
`/opt/tree-overlay/overlay-manifest.json` 与 `/opt/tree-dflash2/release-lock.json`。
W4A4 默认关闭。在 Thor 的启动命令中添加 `-e TF_TREE_VERIFY_THOR_W4A4=1`
即可开启，移除环境变量即可回滚。历史 W4A4 的全模型逐 token 门禁曾失败，
开启后需在 SM110 上重新验收。

## 检查服务与 DFlash2 实际运行

服务就绪后，检查健康状态、模型列表、一次流式补全和指标。将监听端口、模型名或
精度等参数改为其他值时，按实际配置核验回执。

```bash
docker logs "$name" 2>&1 | grep -F TREE_DFLASH2_GPU
curl -fsS http://127.0.0.1:18049/health
curl -fsS http://127.0.0.1:18049/v1/models
curl -fsSN http://127.0.0.1:18049/v1/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen3.8-27b","prompt":"The capital of France is","temperature":0,"seed":11230,"max_tokens":128,"ignore_eos":true,"stream":true,"return_token_ids":true}'
curl -fsS http://127.0.0.1:18049/metrics |
    grep -E '^vllm:(spec_decode_num_(draft|accepted)_tokens_total|tensorfold_batch_graph_bucket_total)'
```

核对正式请求窗口前后的草拟与接受 token 增量。验树和状态提交路径可查看服务日志，
`vllm:tensorfold_batch_graph_bucket_total` 按实际批大小和执行路径计数。
验证 SM110 FP8 prefill 时，使用符合条件的请求并检查编译产物或 profiler。
服务冒烟之后可用固定 ShareGPT 提示包做逐 token 验收。

结束测试时执行 `docker stop -t 30 "$name"`。

[AMD64 / SM89 FreeToken 镜像构建指南](../../qwen36_freetoken/patch_and_image.md)
