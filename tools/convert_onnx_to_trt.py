#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TensorRT 引擎转换工具
用于诊断和修复 ONNX 到 TensorRT 引擎转换问题
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path


def check_directory(path):
    """检查目录是否存在，如果不存在则创建"""
    dir_path = Path(path).parent
    if not dir_path.exists():
        print(f"[INFO] 目录不存在，正在创建: {dir_path}")
        try:
            dir_path.mkdir(parents=True, exist_ok=True)
            print(f"[SUCCESS] 目录创建成功: {dir_path}")
            return True
        except Exception as e:
            print(f"[ERROR] 无法创建目录 {dir_path}: {e}")
            return False
    else:
        print(f"[INFO] 目录已存在: {dir_path}")
        return True


def check_write_permission(path):
    """检查目录写权限"""
    dir_path = Path(path).parent
    if not os.access(dir_path, os.W_OK):
        print(f"[ERROR] 目录没有写权限: {dir_path}")
        return False
    print(f"[INFO] 目录有写权限: {dir_path}")
    return True


def check_disk_space(path, required_gb=5):
    """检查磁盘空间（GB）"""
    try:
        stat = shutil.disk_usage(Path(path).parent)
        free_gb = stat.free / (1024 ** 3)
        print(f"[INFO] 可用磁盘空间: {free_gb:.2f} GB")
        if free_gb < required_gb:
            print(f"[WARNING] 可用磁盘空间不足 {required_gb} GB，可能影响引擎保存")
            return False
        return True
    except Exception as e:
        print(f"[WARNING] 无法检查磁盘空间: {e}")
        return True  # 假设有足够空间


def check_onnx_file(onnx_path):
    """检查 ONNX 文件是否存在"""
    if not os.path.exists(onnx_path):
        print(f"[ERROR] ONNX 文件不存在: {onnx_path}")
        return False
    file_size = os.path.getsize(onnx_path) / (1024 ** 2)  # MB
    print(f"[INFO] ONNX 文件存在，大小: {file_size:.2f} MB")
    return True


def convert_onnx_to_trt(onnx_path, engine_path, workspace_size=4096, fp16=True, verbose=True):
    """
    将 ONNX 模型转换为 TensorRT 引擎
    
    Args:
        onnx_path: ONNX 模型路径
        engine_path: 输出引擎文件路径
        workspace_size: 工作空间大小 (MB)
        fp16: 是否使用 FP16 精度
        verbose: 是否显示详细输出
    """
    print("\n" + "="*80)
    print("开始 TensorRT 引擎转换")
    print("="*80)
    
    # 检查输入文件
    if not check_onnx_file(onnx_path):
        return False
    
    # 检查输出目录
    if not check_directory(engine_path):
        return False
    
    if not check_write_permission(engine_path):
        return False
    
    # 检查磁盘空间
    check_disk_space(engine_path)
    
    # 构建 trtexec 命令
    cmd = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        f"--workspace={workspace_size}",
    ]
    
    if fp16:
        cmd.append("--fp16")
    
    if verbose:
        cmd.append("--verbose")
    
    # 添加其他有用的选项
    cmd.extend([
        "--noTF32",  # 禁用 TF32（如果需要更精确的结果）
        "--timingCacheFile=/tmp/trt_timing_cache.cache",  # 使用时序缓存加速
    ])
    
    print(f"\n[INFO] 执行命令: {' '.join(cmd)}")
    print("-"*80)
    
    try:
        # 执行转换
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False
        )
        
        # 输出结果
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        
        if result.returncode == 0:
            if os.path.exists(engine_path):
                engine_size = os.path.getsize(engine_path) / (1024 ** 2)  # MB
                print(f"\n[SUCCESS] 引擎文件保存成功!")
                print(f"[INFO] 引擎文件路径: {engine_path}")
                print(f"[INFO] 引擎文件大小: {engine_size:.2f} MB")
                return True
            else:
                print(f"\n[ERROR] 转换完成但引擎文件不存在: {engine_path}")
                return False
        else:
            print(f"\n[ERROR] 转换失败，返回码: {result.returncode}")
            return False
            
    except FileNotFoundError:
        print(f"\n[ERROR] trtexec 命令未找到，请确保 TensorRT 已正确安装")
        print("[INFO] 通常 trtexec 位于: /usr/src/tensorrt/bin/trtexec")
        return False
    except Exception as e:
        print(f"\n[ERROR] 转换过程中发生错误: {e}")
        return False


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='将 ONNX 模型转换为 TensorRT 引擎',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python convert_onnx_to_trt.py \\
    --onnx /path/to/model.onnx \\
    --engine /path/to/model.engine
  
  python convert_onnx_to_trt.py \\
    --onnx /mnt/pfs/neolix-ad-aiinfra/personal/zhanghaowen/models/unitap/unitap_v0.7.onnx \\
    --engine /mnt/pfs/neolix-ad-aiinfra/personal/zhanghaowen/models/unitap/unitap_v0.7.engine \\
    --workspace 8192 \\
    --no-fp16
        """
    )
    
    parser.add_argument(
        '--onnx',
        type=str,
        required=True,
        help='输入 ONNX 模型路径'
    )
    
    parser.add_argument(
        '--engine',
        type=str,
        required=True,
        help='输出 TensorRT 引擎文件路径'
    )
    
    parser.add_argument(
        '--workspace',
        type=int,
        default=4096,
        help='TensorRT 工作空间大小 (MB)，默认: 4096'
    )
    
    parser.add_argument(
        '--no-fp16',
        action='store_true',
        help='禁用 FP16 精度（使用 FP32）'
    )
    
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='减少输出信息'
    )
    
    args = parser.parse_args()
    
    # 转换为绝对路径
    onnx_path = os.path.abspath(args.onnx)
    engine_path = os.path.abspath(args.engine)
    
    print("="*80)
    print("TensorRT 引擎转换工具")
    print("="*80)
    print(f"ONNX 模型: {onnx_path}")
    print(f"输出引擎: {engine_path}")
    print(f"工作空间: {args.workspace} MB")
    print(f"FP16 精度: {not args.no_fp16}")
    print("="*80)
    
    # 执行转换
    success = convert_onnx_to_trt(
        onnx_path=onnx_path,
        engine_path=engine_path,
        workspace_size=args.workspace,
        fp16=not args.no_fp16,
        verbose=not args.quiet
    )
    
    if success:
        print("\n" + "="*80)
        print("转换完成!")
        print("="*80)
        sys.exit(0)
    else:
        print("\n" + "="*80)
        print("转换失败! 请检查上述错误信息")
        print("="*80)
        print("\n常见问题排查:")
        print("1. 检查目标目录是否存在且有写权限")
        print("2. 检查磁盘空间是否充足")
        print("3. 检查 TensorRT 版本是否兼容")
        print("4. 尝试使用 --no-fp16 选项")
        print("5. 尝试增加 --workspace 大小")
        sys.exit(1)


if __name__ == '__main__':
    main()
