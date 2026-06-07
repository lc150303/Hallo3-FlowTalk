# Hallo3 Stage 1 改动计划：音频输入链路重构

## 1. 现有架构分析

### 1.1 整体架构流程图

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           Hallo3 现有模型架构                                      │
└─────────────────────────────────────────────────────────────────────────────────┘

                              ┌──────────────┐
                              │  Audio Input  │
                              └──────┬───────┘
                                     │
                                     ▼
                          ┌──────────────────────┐
                          │  AudioProcessor       │
                          │  (人声分离 + Wav2Vec)   │
                          └──────────┬───────────┘
                                     │ audio_emb: [B, T, 768]
                                     ▼
                          ┌──────────────────────┐
                          │  AudioProjModel       │
                          │  (Linear + Conv1d)    │
                          └──────────┬───────────┘
                                     │ audio_context: [B, T, 32, 1024]
                                     ▼
┌──────────────┐          ┌──────────────────────────────────────────────────────┐
│  Text Input  │          │                    DiT Backbone                      │
└──────┬───────┘          │                                                      │
       │                  │  ┌────────────────────────────────────────────────┐  │
       ▼                  │  │  Transformer Layer (×42)                       │  │
┌──────────────┐          │  │                                                │  │
│  T5 Encoder  │          │  │  ┌─────────────┐   ┌─────────────────────────┐│  │
└──────┬───────┘          │  │  │ Self-Attn   │   │ Cross-Attn (Audio)      ││  │
       │ text_emb         │  │  │ + RoPE      │   │ audio_input_layernorm   ││  │
       │                  │  │  └─────────────┘   │ audio_attn              ││  │
       ▼                  │  │                    └─────────────────────────┘│  │
┌──────────────┐          │  │  ┌─────────────┐   ┌─────────────────────────┐│  │
│ Image Input  │          │  │  │ MLP         │   │ Cross-Attn (Face)       ││  │
│ (Ref + Mask) │          │  │  └─────────────┘   │ face_input_layernorm    ││  │
└──────┬───────┘          │  │                    │ face_attn               ││  │
       │                  │  │                    └─────────────────────────┘│  │
       ▼                  │  └────────────────────────────────────────────────┘  │
┌──────────────┐          │                                                      │
│  VAE Encode  │          │  ┌────────────────────────────────────────────────┐  │
└──────┬───────┘          │  │  RefNet (参考网络)                              │  │
       │ latent           │  │  - 提取 ref_image 特征到 bank                   │  │
       ▼                  │  │  - 每层输出存入 layer.bank                      │  │
┌──────────────┐          │  └────────────────────────────────────────────────┘  │
│ Concat +     │          │                                                      │
│ Noise Input  │──────────│──────────────────────────────────────────────────────│
│ (纯高斯噪声)  │          │                                                      │
└──────────────┘          └──────────────────────────────────────────────────────┘
                                                          │
                                                          ▼
                                                 ┌──────────────┐
                                                 │  VAE Decode  │
                                                 └──────┬───────┘
                                                        │
                                                        ▼
                                                 ┌──────────────┐
                                                 │ Video Output │
                                                 └──────────────┘
```

### 1.2 关键代码引用

| 模块 | 文件路径 | 关键类/函数 |
|------|---------|------------|
| 音频处理 | [audio_processor.py](hallo3/hallo3/sgm/utils/audio_processor.py) | `AudioProcessor.preprocess()` |
| 音频投影 | [dit_video_concat.py](hallo3/hallo3/dit_video_concat.py#L345-L416) | `AudioProjModel` |
| 音频注意力 | [dit_video_concat.py](hallo3/hallo3/dit_video_concat.py#L577-L588) | `AdaLNMixin.layer_forward()` 中 audio_attn |
| 主干网络 | [diffusion_video.py](hallo3/hallo3/diffusion_video.py) | `SATVideoDiffusionEngine` |
| 推理入口 | [sample_video.py](hallo3/hallo3/sample_video.py#L202-L451) | `sampling_main()` |
| 模型配置 | [cogvideox_5b_i2v_s1.yaml](hallo3/configs/cogvideox_5b_i2v_s1.yaml) | `network_config.params.add_audio_module: False` |

### 1.3 现有音频链路数据流

```
AudioProcessor.preprocess()
    ├── 人声分离 (audio-separator)
    ├── Wav2Vec2 特征提取
    └── output: audio_emb [T, 1, 768]

process_audio_emb()  # sample_video.py:161-171
    └── 5帧窗口滑动拼接: [T, 5, 768]

AudioProjModel.forward()  # dit_video_concat.py:380-416
    ├── Linear(input_dim → 512) → relu
    ├── Linear(512 → 512) → relu
    ├── Linear(512 → 32×1024)
    ├── Conv1d 下采样 ×2
    └── output: [B, T, 32, 1024]  (32个context token, 每个1024维)

Transformer Layer 中的 Audio Cross-Attention  # dit_video_concat.py:577-588
    ├── img_hidden_states → audio_input_layernorm
    ├── rearrange: [B, T×N, D] → [B×T, N, D]
    ├── Cross-Attention(Q=img, KV=audio)
    └── rearrange back + residual
```

---

## 2. Stage 1 改动目标

将音频信号从 **cross-attention 旁路注入** 改为 **noise input 主路注入**：

- **现有方式**: 音频作为 KV 通过 cross-attention 注入每层 Transformer
- **目标方式**: 音频 dMel 信号与噪声混合后作为模型输入

### 2.1 核心思路

借鉴 Flow Matching 的思路：
1. 构建 $x_0$ = 加噪 dMel 信号（音频条件）
2. 构建 $x_1$ = 干净视频帧 latent（目标）
3. 训练模型拟合 ${\Phi}_t(x): x_0 \rightarrow x_1$
4. 推理时从 dMel 信号出发，逐步去噪生成视频

---

## 3. 改动计划

### 3.1 新增 dMel 提取模块

**目标**: 集成 `./dmel` 项目，提取音频的 dMel 特征

**改动文件**:
- 新增 `hallo3/hallo3/sgm/utils/dmel_processor.py`

**实现要点**:
```python
# 新增 DmelProcessor 类
class DmelProcessor:
    def __init__(self, n_filterbank=80, n_bits=8, ...):
        self.dmel_extractor = DiscretizedLogMelFbank(...)
    
    def preprocess(self, wav_file, target_length):
        # 1. 人声分离 (复用现有 AudioProcessor 的分离器)
        # 2. 提取 dMel 特征: [T, C] → [T, 80]
        # 3. 逆离散化回连续值: [T, 80]
        # 4. 插值到目标长度: [target_length, 80]
        return dmel_features
```

**参考**: [dmel/dmel.py](../dmel/dmel/dmel.py#L238-L371) `DiscretizedLogMelFbank`

**疑问**: dMel 输出是离散 token 还是连续值？
- 若用作 diffusion input，需要连续值 → 使用 `inv_discretize_func()` 逆量化
- 输出形状需调整为与 latent 空间兼容: [T, C] → [T, C, 1, 1] 或 reshape 到 spatial 维度

### 3.2 修改模型输入层

**目标**: 将 dMel 信号注入到 noise input，替换/混合纯高斯噪声

**改动文件**:
- [dit_video_concat.py](hallo3/hallo3/dit_video_concat.py#L842-L884) `DiffusionTransformer.forward()`
- [diffusion_video.py](hallo3/hallo3/diffusion_video.py#L284-L335) `SATVideoDiffusionEngine.sample()`
- [diffusion_video.py](hallo3/hallo3/diffusion_video.py#L194-L243) `shared_step()`

**实现要点**:

```python
# 1. dMel 信号变换到 latent 空间形状
def transform_dmel_to_latent(dmel, target_shape):
    """
    dmel: [B, T_audio, C_mel]  (C_mel=80)
    target_shape: (B, T, C_latent, H, W)  (C_latent=16)
    
    方案A: Linear projection
        dmel → Linear(80 → C_latent*H*W) → reshape
        
    方案B: Conv + Upsample
        dmel → Conv1d → reshape → Upsample to (H, W)
    """
    pass

# 2. 修改 sample() 中的噪声初始化
# 现有: randn = torch.randn(batch_size, *shape)
# 改为: randn = alpha * dmel_latent + (1-alpha) * noise
def sample(..., audio_emb, dmel_emb, ...):
    dmel_latent = transform_dmel_to_latent(dmel_emb, shape)
    randn = torch.randn(batch_size, *shape)
    
    # Flow Matching 风格的混合
    # t=0 时接近 dmel_latent, t=1 时接近纯噪声
    sigma = ...  # 根据 timestep 调整
    randn = sigma * randn + (1 - sigma) * dmel_latent
    
    # 后续采样流程不变
    ...
```

**关键配置项**:
```yaml
# 新增配置
model:
  dmel_input: True  # 启用 dMel 输入模式
  dmel_config:
    n_filterbank: 80
    n_bits: 8
    projection_type: "linear"  # or "conv"
  
  # 保留旧链路开关
  add_audio_module: True  # cross-attention 音频模块
```

### 3.3 修改训练策略

**目标**: 实现 Flow Matching 风格的训练

**改动文件**:
- [diffusion_video.py](hallo3/hallo3/diffusion_video.py#L194-L243) `shared_step()`
- 新增或修改 loss 函数

**实现要点**:

```python
def shared_step(self, batch, mask_rate=0.1):
    x = self.get_input(batch)  # 视频 latent [B, T, C, H, W]
    
    # 新增: 获取 dMel 特征
    dmel_emb = batch.get("dmel_emb", None)
    if dmel_emb is not None and self.dmel_input:
        dmel_latent = self.transform_dmel_to_latent(dmel_emb, x.shape)
        
        # Flow Matching: 构建 x_0 → x_1 的路径
        # t ~ U(0, 1)
        t = torch.rand(x.shape[0], device=x.device)
        
        # x_t = (1-t) * x_0 + t * x_1 + noise
        noise = torch.randn_like(x)
        x_0 = dmel_latent  # 音频条件作为起点
        x_1 = x  # 干净视频帧作为终点
        x_t = (1 - t) * x_0 + t * x_1 + sigma * noise
        
        # 模型预测 velocity: v = x_1 - x_0
        target = x_1 - x_0
    else:
        # 原有 DDPM 训练逻辑
        ...
    
    loss = self.loss_fn(...)
    return loss, loss_dict
```

**关键改动**:
1. 采样 timestep 从离散改为连续: `t ~ U(0, 1)`
2. 噪声调度从 DDPM 改为 Flow Matching 的线性插值
3. Loss 目标从预测噪声 ε 改为预测 velocity v

### 3.4 保留旧音频链路

**目标**: 并行保留现有 cross-attention 音频注入方式

**改动文件**:
- [dit_video_concat.py](hallo3/hallo3/dit_video_concat.py) `BaseTransformerLayer`
- [cogvideox_5b_i2v_s1.yaml](hallo3/configs/cogvideox_5b_i2v_s1.yaml)

**实现要点**:
```python
class AdaLNMixin:
    def layer_forward(self, hidden_states, mask, audio, face_emb, ref_feat, **kwargs):
        ...
        # 音频 cross-attention (保留但可选)
        if layer.add_audio_module and not kwargs.get("use_dmel_input", False):
            audio_attn_input = layer.audio_input_layernorm(img_hidden_states)
            ...
            audio_attn_output = layer.audio_attn(audio_attn_input, mask, **kwargs)
            img_hidden_states = img_hidden_states + audio_attn_output
        ...
```

**配置切换**:
```yaml
# dMel 输入模式
model:
  dmel_input: True
  add_audio_module: False  # 禁用 cross-attention 音频

# 传统模式
model:
  dmel_input: False
  add_audio_module: True  # 启用 cross-attention 音频
```

### 3.5 数据流整合

**新增数据流**:
```
┌──────────────┐
│  Audio Input │
└──────┬───────┘
       │
       ├─────────────────────────────────────────────────────┐
       │                                                     │
       ▼                                                     ▼
┌──────────────┐                                   ┌──────────────────┐
│ DmelProcessor│                                   │ AudioProcessor   │
│ (新增)       │                                   │ (现有,可选)       │
└──────┬───────┘                                   └────────┬─────────┘
       │ dmel_feat: [T, 80]                                │ audio_emb: [T, 5, 768]
       ▼                                                     ▼
┌──────────────────┐                               ┌──────────────────┐
│ DmelProjection   │                               │ AudioProjModel   │
│ (新增,Linear/Conv)│                               │ (现有)            │
└──────┬───────────┘                               └────────┬─────────┘
       │ dmel_latent: [B,T,C,H,W]                          │
       ▼                                                     ▼
┌──────────────────────────────────────────────────────────────────────┐
│                         DiT Backbone                                  │
│                                                                       │
│  dmel_latent 混入 noise input ──────────────────────────────────────► │
│                                                                       │
│                                     audio_context 通过 cross-attn ──► │
│                                       (当 add_audio_module=True)       │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 4. 实施步骤

### Step 1: 集成 dMel 提取
- [ ] 新增 `dmel_processor.py`，封装 `DiscretizedLogMelFbank`
- [ ] 在 `AudioProcessor` 中添加 dMel 提取接口
- [ ] 验证 dMel 输出形状和数值范围

### Step 2: 新增 dMel 投影层
- [ ] 在 `dit_video_concat.py` 中新增 `DmelProjection` 模块
- [ ] 实现 `dmel_to_latent()` 变换函数
- [ ] 配置投影方式 (Linear / Conv)

### Step 3: 修改输入层
- [ ] 修改 `SATVideoDiffusionEngine.sample()` 支持 dMel 输入
- [ ] 修改 `shared_step()` 支持 Flow Mixing 训练
- [ ] 新增 `dmel_input` 配置开关

### Step 4: 训练策略适配
- [ ] 实现 Flow Matching 的 timestep 采样
- [ ] 修改 loss 函数支持 velocity 预测
- [ ] 验证训练收敛性

### Step 5: 保留旧链路
- [ ] 在 `AdaLNMixin.layer_forward()` 中添加条件判断
- [ ] 配置文件支持两种模式切换
- [ ] 回归测试确保旧模式正常工作

---

## 5. 设计决策确认

### 5.1 dMel 投影方案：Full Linear 映射

```
dmel [T, 80] → Linear(80 → 16*H*W) → reshape → [T, 16, H, W]
```

- H=60, W=90 (VAE 下采样后)
- 参数量: `80 × 16 × 60 × 90 = 6,912,000` (~6.9M)
- 优点: 完整映射到 latent 空间，保留空间信息
- 实现: 新增 `DmelProjection` 模块

### 5.2 训练策略：Flow Matching 与 DDPM 并存可切换

```yaml
# 配置文件切换
model:
  training_mode: "flow_matching"  # or "ddpm"
  
  flow_matching_config:
    sigma_schedule: "linear"  # sigma(t) = sqrt(t * (1-t))
    velocity_prediction: true
  
  ddm_config:
    noise_schedule: "zero_snr"
    ...
```

### 5.3 数据准备：预提取缓存

- 提供 `preprocess_dmel.py` 脚本预提取 dMel 特征
- 存储格式: `.npy` 或 `.pt` 文件
- 训练时直接加载，避免实时 I/O 开销
- 文件命名: `{video_id}_dmel.npy`

### 5.4 推理时初始噪声

- `t=0`: dMel 信号 (音频条件)
- `t=1`: 纯高斯噪声
- 推理时从 `t=T_start` 开始去噪，初始输入为 dMel 混合噪声
- 需要修改 sampler 初始化逻辑

---

## 6. 风险评估

| 风险项 | 影响 | 缓解措施 |
|--------|------|----------|
| dMel 与 latent 空间不匹配 | 生成质量下降 | 先用简单投影验证，再优化 |
| Flow Matching 训练不稳定 | 收敛困难 | 保留 DDPM 作为 baseline 对比 |
| 旧链路回归问题 | 功能退化 | 完整的单元测试覆盖 |
| 显存增加 | 训练/推理成本 | 梯度检查点 + 混合精度 |
