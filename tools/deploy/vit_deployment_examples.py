"""
ViT模型部署加速示例代码
包含多种部署优化方法的实现示例
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple
import time


class ViTDeploymentOptimizer:
    """ViT模型部署优化器"""
    
    def __init__(self, model: nn.Module, device: str = 'cuda'):
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()
    
    def export_to_onnx(self, 
                       output_path: str,
                       input_shape: Tuple[int, ...] = (1, 3, 224, 224),
                       dynamic_axes: Optional[dict] = None,
                       opset_version: int = 13):
        """
        导出模型为ONNX格式
        
        Args:
            output_path: 输出路径
            input_shape: 输入形状
            dynamic_axes: 动态轴配置
            opset_version: ONNX opset版本
        """
        dummy_input = torch.randn(*input_shape).to(self.device)
        
        if dynamic_axes is None:
            dynamic_axes = {
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        
        torch.onnx.export(
            self.model,
            dummy_input,
            output_path,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes=dynamic_axes,
            opset_version=opset_version,
            do_constant_folding=True,
            export_params=True
        )
        print(f"模型已导出到: {output_path}")
    
    def quantize_int8(self, 
                      calibration_data: list,
                      method: str = 'static'):
        """
        INT8量化
        
        Args:
            calibration_data: 校准数据集
            method: 量化方法 ('static' 或 'dynamic')
        """
        if method == 'static':
            # 静态量化
            self.model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
            torch.quantization.prepare(self.model, inplace=True)
            
            # 校准
            print("开始校准...")
            with torch.no_grad():
                for data in calibration_data:
                    if isinstance(data, torch.Tensor):
                        _ = self.model(data.to(self.device))
                    else:
                        _ = self.model(torch.tensor(data).to(self.device))
            
            # 转换
            quantized_model = torch.quantization.convert(self.model, inplace=False)
            print("INT8静态量化完成")
            return quantized_model
        
        elif method == 'dynamic':
            # 动态量化
            quantized_model = torch.quantization.quantize_dynamic(
                self.model,
                {nn.Linear, nn.Conv2d},
                dtype=torch.qint8
            )
            print("INT8动态量化完成")
            return quantized_model
    
    def convert_to_fp16(self):
        """转换为FP16精度"""
        fp16_model = self.model.half()
        print("模型已转换为FP16")
        return fp16_model
    
    def optimize_with_torch_compile(self, mode: str = 'reduce-overhead'):
        """
        使用torch.compile优化（PyTorch 2.0+）
        
        Args:
            mode: 编译模式 ('default', 'reduce-overhead', 'max-autotune')
        """
        try:
            optimized_model = torch.compile(self.model, mode=mode)
            print(f"模型已使用torch.compile优化 (mode={mode})")
            return optimized_model
        except Exception as e:
            print(f"torch.compile不可用: {e}")
            return self.model
    
    def benchmark(self, 
                  input_tensor: torch.Tensor,
                  num_iterations: int = 100,
                  warmup: int = 10) -> dict:
        """
        性能基准测试
        
        Returns:
            包含平均时间、FPS、内存使用等信息的字典
        """
        self.model.eval()
        
        # 预热
        print(f"预热 {warmup} 次...")
        with torch.no_grad():
            for _ in range(warmup):
                _ = self.model(input_tensor)
        
        if self.device == 'cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        
        # 基准测试
        print(f"开始基准测试 ({num_iterations} 次)...")
        start_time = time.time()
        
        with torch.no_grad():
            for _ in range(num_iterations):
                _ = self.model(input_tensor)
        
        if self.device == 'cuda':
            torch.cuda.synchronize()
            end_time = time.time()
            peak_memory = torch.cuda.max_memory_allocated() / 1024**2  # MB
        else:
            end_time = time.time()
            peak_memory = 0
        
        avg_time = (end_time - start_time) / num_iterations
        fps = 1.0 / avg_time
        
        results = {
            'avg_latency_ms': avg_time * 1000,
            'fps': fps,
            'peak_memory_mb': peak_memory,
            'throughput_samples_per_sec': fps * input_tensor.shape[0]
        }
        
        print(f"平均延迟: {results['avg_latency_ms']:.2f} ms")
        print(f"FPS: {results['fps']:.2f}")
        if peak_memory > 0:
            print(f"峰值内存: {results['peak_memory_mb']:.2f} MB")
        
        return results


def optimize_attention_for_deployment(attention_module: nn.Module):
    """
    优化Attention模块用于部署
    
    可以替换为Flash Attention或其他优化版本
    """
    # 这里可以替换为Flash Attention实现
    # from flash_attn import flash_attn_func
    return attention_module


def create_onnxruntime_session(onnx_path: str, 
                               use_tensorrt: bool = False,
                               use_fp16: bool = False):
    """
    创建ONNX Runtime推理会话
    
    Args:
        onnx_path: ONNX模型路径
        use_tensorrt: 是否使用TensorRT加速
        use_fp16: 是否使用FP16精度
    """
    try:
        import onnxruntime as ort
        
        providers = []
        
        if use_tensorrt:
            # TensorRT执行提供者
            providers.append(('TensorrtExecutionProvider', {
                'device_id': 0,
                'trt_max_workspace_size': 2**30,  # 1GB
                'trt_fp16_enable': use_fp16,
                'trt_engine_cache_enable': True,
                'trt_engine_cache_path': './trt_cache'
            }))
        
        # CUDA执行提供者
        providers.append(('CUDAExecutionProvider', {
            'device_id': 0,
            'cudnn_conv_algo_search': 'EXHAUSTIVE',
            'do_copy_in_default_stream': True,
        }))
        
        # CPU执行提供者（备用）
        providers.append('CPUExecutionProvider')
        
        session = ort.InferenceSession(
            onnx_path,
            providers=providers
        )
        
        print(f"ONNX Runtime会话已创建")
        print(f"使用的执行提供者: {session.get_providers()}")
        
        return session
    
    except ImportError:
        print("onnxruntime未安装，请运行: pip install onnxruntime-gpu")
        return None


def benchmark_onnxruntime(session, 
                          input_name: str,
                          input_data: np.ndarray,
                          num_iterations: int = 100):
    """ONNX Runtime性能测试"""
    import onnxruntime as ort
    
    # 预热
    for _ in range(10):
        _ = session.run(None, {input_name: input_data})
    
    # 基准测试
    start_time = time.time()
    for _ in range(num_iterations):
        _ = session.run(None, {input_name: input_data})
    end_time = time.time()
    
    avg_time = (end_time - start_time) / num_iterations
    fps = 1.0 / avg_time
    
    print(f"ONNX Runtime平均延迟: {avg_time*1000:.2f} ms")
    print(f"ONNX Runtime FPS: {fps:.2f}")
    
    return {'avg_latency_ms': avg_time * 1000, 'fps': fps}


def optimize_vit_for_inference(model: nn.Module):
    """
    ViT模型推理优化
    
    包括：
    - 融合BatchNorm
    - 移除Dropout
    - 优化LayerNorm
    """
    model.eval()
    
    # 移除Dropout（推理时不需要）
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0
    
    # 融合BatchNorm（如果使用）
    # torch.quantization.fuse_modules可以融合Conv+BN+ReLU
    
    return model


# 使用示例
if __name__ == "__main__":
    # 示例：假设你有一个ViT模型
    # from transformers import ViTModel
    # model = ViTModel.from_pretrained('google/vit-base-patch16-224')
    
    # 创建优化器
    # optimizer = ViTDeploymentOptimizer(model)
    
    # 1. 导出ONNX
    # optimizer.export_to_onnx('vit_model.onnx')
    
    # 2. FP16优化
    # fp16_model = optimizer.convert_to_fp16()
    
    # 3. 性能测试
    # dummy_input = torch.randn(1, 3, 224, 224).cuda()
    # results = optimizer.benchmark(dummy_input)
    
    # 4. ONNX Runtime部署
    # session = create_onnxruntime_session('vit_model.onnx', use_tensorrt=True)
    # if session:
    #     input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
    #     benchmark_onnxruntime(session, 'input', input_data)
    
    print("ViT部署优化示例代码已加载")
    print("请根据你的具体模型修改代码")
