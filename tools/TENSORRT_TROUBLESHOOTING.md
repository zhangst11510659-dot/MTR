# TensorRT 引擎保存失败问题排查指南

## 问题描述

在使用 `trtexec` 将 ONNX 模型转换为 TensorRT 引擎时，可能会遇到以下错误：

```
[E] Saving engine to file failed.
[E] Engine set up failed
```

## 快速诊断

使用诊断工具检查问题：

```bash
python tools/diagnose_trt_issue.py \
  --onnx /mnt/pfs/neolix-ad-aiinfra/personal/zhanghaowen/models/unitap/unitap_v0.7.onnx \
  --engine /mnt/pfs/neolix-ad-aiinfra/personal/zhanghaowen/models/unitap/unitap_v0.7.engine
```

## 常见原因和解决方案

### 1. 输出目录不存在或没有写权限

**症状**: 诊断工具显示目录不存在或没有写权限

**解决方案**:
```bash
# 创建目录
mkdir -p /mnt/pfs/neolix-ad-aiinfra/personal/zhanghaowen/models/unitap/

# 检查并修复权限
chmod 755 /mnt/pfs/neolix-ad-aiinfra/personal/zhanghaowen/models/unitap/
```

### 2. 磁盘空间不足

**症状**: 诊断工具显示可用空间不足

**解决方案**:
- 清理磁盘空间
- 选择其他有足够空间的存储位置
- 检查是否有足够的临时空间（TensorRT 可能需要额外的临时空间）

### 3. 文件路径问题

**症状**: 路径过长或包含特殊字符

**解决方案**:
- 使用较短的路径
- 避免在路径中使用空格等特殊字符
- 使用绝对路径而不是相对路径

### 4. TensorRT 版本或配置问题

**症状**: 其他检查都正常，但仍然失败

**解决方案**:
- 检查 TensorRT 版本兼容性
- 尝试禁用 FP16 精度
- 减少工作空间大小
- 检查 ONNX 模型是否包含不支持的算子

## 使用改进的转换脚本

我们提供了一个改进的转换脚本，包含更好的错误处理和诊断：

```bash
python tools/convert_onnx_to_trt.py \
  --onnx /mnt/pfs/neolix-ad-aiinfra/personal/zhanghaowen/models/unitap/unitap_v0.7.onnx \
  --engine /mnt/pfs/neolix-ad-aiinfra/personal/zhanghaowen/models/unitap/unitap_v0.7.engine
```

### 选项说明

- `--onnx`: ONNX 模型路径（必需）
- `--engine`: 输出引擎文件路径（必需）
- `--workspace`: TensorRT 工作空间大小 (MB)，默认: 4096
- `--no-fp16`: 禁用 FP16 精度（使用 FP32）
- `--quiet`: 减少输出信息

### 示例

```bash
# 基本用法
python tools/convert_onnx_to_trt.py \
  --onnx model.onnx \
  --engine model.engine

# 使用 FP32 精度（如果 FP16 有问题）
python tools/convert_onnx_to_trt.py \
  --onnx model.onnx \
  --engine model.engine \
  --no-fp16

# 增加工作空间大小
python tools/convert_onnx_to_trt.py \
  --onnx model.onnx \
  --engine model.engine \
  --workspace 8192
```

## 手动排查步骤

如果工具无法解决问题，可以手动检查：

1. **检查目录权限**:
   ```bash
   ls -ld /mnt/pfs/neolix-ad-aiinfra/personal/zhanghaowen/models/unitap/
   ```

2. **检查磁盘空间**:
   ```bash
   df -h /mnt/pfs/neolix-ad-aiinfra/personal/zhanghaowen/models/unitap/
   ```

3. **测试写权限**:
   ```bash
   touch /mnt/pfs/neolix-ad-aiinfra/personal/zhanghaowen/models/unitap/test.txt
   rm /mnt/pfs/neolix-ad-aiinfra/personal/zhanghaowen/models/unitap/test.txt
   ```

4. **检查 TensorRT 版本**:
   ```bash
   trtexec --version
   ```

5. **查看详细日志**:
   在转换命令中添加 `--verbose` 选项查看更详细的错误信息

## 其他建议

1. **使用临时目录测试**: 先在本地有写权限的目录测试，确认 TensorRT 工作正常
2. **检查网络文件系统**: 如果路径在 NFS 或其他网络文件系统上，可能存在延迟或权限问题
3. **检查文件系统类型**: 某些文件系统可能对文件大小或路径长度有限制
4. **查看系统日志**: 检查系统日志（如 `/var/log/syslog`）获取更多错误信息

## 联系支持

如果问题仍然存在，请提供以下信息：
- 诊断工具的输出
- TensorRT 版本 (`trtexec --version`)
- 系统信息 (`uname -a`)
- 完整的错误日志
