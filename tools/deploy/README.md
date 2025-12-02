# ViT模型部署加速工具

## 快速开始

### 1. 安装依赖

```bash
# 基础依赖
pip install torch torchvision

# ONNX Runtime (GPU版本)
pip install onnxruntime-gpu

# TensorRT (可选，需要NVIDIA GPU)
# 需要从NVIDIA官网下载安装

# Flash Attention (可选)
pip install flash-attn
```

### 2. 基本使用

```python
from vit_deployment_examples import ViTDeploymentOptimizer
import torch

# 加载你的ViT模型
model = your_vit_model()
model.eval()

# 创建优化器
optimizer = ViTDeploymentOptimizer(model, device='cuda')

# 导出ONNX
optimizer.export_to_onnx('vit_model.onnx', input_shape=(1, 3, 224, 224))

# 性能测试
dummy_input = torch.randn(1, 3, 224, 224).cuda()
results = optimizer.benchmark(dummy_input)
```

### 3. 使用ONNX Runtime部署

```python
from vit_deployment_examples import create_onnxruntime_session, benchmark_onnxruntime
import numpy as np

# 创建会话（使用TensorRT加速）
session = create_onnxruntime_session(
    'vit_model.onnx',
    use_tensorrt=True,
    use_fp16=True
)

# 推理
input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
output = session.run(None, {'input': input_data})

# 性能测试
benchmark_onnxruntime(session, 'input', input_data)
```

## 优化方案对比

| 方案 | 速度提升 | 精度损失 | 适用场景 |
|------|---------|---------|---------|
| FP16 | 1.5-2x | 极小 | NVIDIA GPU (Tensor Core) |
| INT8静态量化 | 2-4x | 小 | 生产环境 |
| TensorRT | 3-5x | 无 | NVIDIA GPU |
| TensorRT + FP16 | 5-10x | 极小 | NVIDIA GPU (推荐) |
| ONNX Runtime | 1.5-3x | 无 | 跨平台 |

## 关键优化点

### ViT特有的优化

1. **Attention优化**
   - 使用Flash Attention减少内存和计算
   - 对于长序列特别有效

2. **动态Shape支持**
   - ViT可能处理不同尺寸的输入
   - 确保部署框架支持动态batch size

3. **批处理优化**
   - 合理设置批处理大小
   - 使用动态批处理提高吞吐量

## 常见问题

### Q: 如何选择量化精度？
A: 
- 如果对精度要求高：使用FP16
- 如果对速度要求高：使用INT8
- 如果两者都要：使用TensorRT + FP16

### Q: TensorRT和ONNX Runtime哪个更好？
A:
- TensorRT：NVIDIA GPU上性能最佳
- ONNX Runtime：跨平台，灵活性高
- 可以结合使用：ONNX Runtime + TensorRT EP

### Q: 如何验证优化后的精度？
A:
- 在验证集上测试准确率
- 对比原始模型和优化模型的输出
- 使用合适的评估指标（如Top-1/Top-5准确率）

## 更多信息

详细文档请参考: `/workspace/docs/VIT_DEPLOYMENT_ACCELERATION.md`
