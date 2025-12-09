#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TensorRT 引擎保存失败诊断工具
用于诊断和排查 TensorRT 引擎保存问题
"""

import os
import sys
import stat
import shutil
from pathlib import Path


def diagnose_trt_issue(onnx_path, engine_path):
    """
    诊断 TensorRT 引擎保存问题
    
    Args:
        onnx_path: ONNX 模型路径
        engine_path: 目标引擎文件路径
    """
    print("="*80)
    print("TensorRT 引擎保存失败诊断工具")
    print("="*80)
    print()
    
    issues = []
    warnings = []
    
    # 1. 检查 ONNX 文件
    print("[1] 检查 ONNX 文件...")
    if not os.path.exists(onnx_path):
        issues.append(f"ONNX 文件不存在: {onnx_path}")
        print(f"  ❌ ONNX 文件不存在: {onnx_path}")
    else:
        file_size = os.path.getsize(onnx_path) / (1024 ** 2)  # MB
        print(f"  ✓ ONNX 文件存在: {onnx_path}")
        print(f"  ✓ 文件大小: {file_size:.2f} MB")
        if not os.access(onnx_path, os.R_OK):
            issues.append(f"ONNX 文件没有读权限: {onnx_path}")
            print(f"  ❌ 文件没有读权限")
        else:
            print(f"  ✓ 文件有读权限")
    print()
    
    # 2. 检查输出目录
    print("[2] 检查输出目录...")
    engine_dir = Path(engine_path).parent
    if not engine_dir.exists():
        issues.append(f"输出目录不存在: {engine_dir}")
        print(f"  ❌ 输出目录不存在: {engine_dir}")
        print(f"  💡 建议: 创建目录 'mkdir -p {engine_dir}'")
    else:
        print(f"  ✓ 输出目录存在: {engine_dir}")
        
        # 检查写权限
        if not os.access(engine_dir, os.W_OK):
            issues.append(f"输出目录没有写权限: {engine_dir}")
            print(f"  ❌ 目录没有写权限")
            print(f"  💡 建议: 修改权限 'chmod 755 {engine_dir}' 或使用 sudo")
        else:
            print(f"  ✓ 目录有写权限")
        
        # 检查目录权限详情
        try:
            dir_stat = os.stat(engine_dir)
            mode = stat.filemode(dir_stat.st_mode)
            print(f"  ✓ 目录权限: {mode}")
        except Exception as e:
            warnings.append(f"无法获取目录权限信息: {e}")
    print()
    
    # 3. 检查磁盘空间
    print("[3] 检查磁盘空间...")
    try:
        stat_result = shutil.disk_usage(engine_dir if engine_dir.exists() else Path(engine_path).parent)
        total_gb = stat_result.total / (1024 ** 3)
        used_gb = stat_result.used / (1024 ** 3)
        free_gb = stat_result.free / (1024 ** 3)
        
        print(f"  ✓ 总空间: {total_gb:.2f} GB")
        print(f"  ✓ 已使用: {used_gb:.2f} GB")
        print(f"  ✓ 可用空间: {free_gb:.2f} GB")
        
        if free_gb < 1.0:
            issues.append(f"磁盘空间不足: 仅剩 {free_gb:.2f} GB")
            print(f"  ❌ 磁盘空间不足!")
            print(f"  💡 建议: 清理磁盘空间或选择其他存储位置")
        elif free_gb < 5.0:
            warnings.append(f"磁盘空间较少: 仅剩 {free_gb:.2f} GB")
            print(f"  ⚠️  磁盘空间较少，建议至少保留 5 GB")
        else:
            print(f"  ✓ 磁盘空间充足")
    except Exception as e:
        warnings.append(f"无法检查磁盘空间: {e}")
        print(f"  ⚠️  无法检查磁盘空间: {e}")
    print()
    
    # 4. 检查文件路径
    print("[4] 检查文件路径...")
    if len(engine_path) > 255:
        warnings.append(f"文件路径过长: {len(engine_path)} 字符")
        print(f"  ⚠️  文件路径较长: {len(engine_path)} 字符")
        print(f"  💡 建议: 使用较短的路径")
    else:
        print(f"  ✓ 文件路径长度正常: {len(engine_path)} 字符")
    
    # 检查路径中的特殊字符
    problematic_chars = [' ', '\n', '\t', '\r']
    found_chars = [c for c in problematic_chars if c in engine_path]
    if found_chars:
        warnings.append(f"路径包含特殊字符: {found_chars}")
        print(f"  ⚠️  路径包含特殊字符: {found_chars}")
        print(f"  💡 建议: 避免在路径中使用空格等特殊字符")
    else:
        print(f"  ✓ 路径格式正常")
    print()
    
    # 5. 检查是否已有引擎文件
    print("[5] 检查现有引擎文件...")
    if os.path.exists(engine_path):
        engine_size = os.path.getsize(engine_path) / (1024 ** 2)  # MB
        print(f"  ⚠️  引擎文件已存在: {engine_path}")
        print(f"  ✓ 文件大小: {engine_size:.2f} MB")
        print(f"  💡 建议: 如果文件损坏，请先删除: rm {engine_path}")
    else:
        print(f"  ✓ 引擎文件不存在（正常）")
    print()
    
    # 6. 检查 TensorRT 环境
    print("[6] 检查 TensorRT 环境...")
    trtexec_paths = [
        "/usr/src/tensorrt/bin/trtexec",
        "/usr/local/bin/trtexec",
        shutil.which("trtexec")
    ]
    
    trtexec_found = False
    for path in trtexec_paths:
        if path and os.path.exists(path):
            print(f"  ✓ 找到 trtexec: {path}")
            trtexec_found = True
            break
    
    if not trtexec_found:
        issues.append("未找到 trtexec 命令")
        print(f"  ❌ 未找到 trtexec 命令")
        print(f"  💡 建议: 确保 TensorRT 已正确安装")
    print()
    
    # 总结
    print("="*80)
    print("诊断总结")
    print("="*80)
    
    if issues:
        print("\n❌ 发现的问题:")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
    
    if warnings:
        print("\n⚠️  警告:")
        for i, warning in enumerate(warnings, 1):
            print(f"  {i}. {warning}")
    
    if not issues and not warnings:
        print("\n✓ 未发现明显问题")
        print("\n如果仍然失败，可能的原因:")
        print("  1. TensorRT 版本兼容性问题")
        print("  2. ONNX 模型包含不支持的算子")
        print("  3. 内存不足（尝试减少 workspace 大小）")
        print("  4. 临时文件系统问题")
    
    print()
    print("="*80)
    
    # 提供修复建议
    if issues:
        print("\n修复建议:")
        print("-"*80)
        
        if any("目录不存在" in issue for issue in issues):
            print(f"1. 创建输出目录:")
            print(f"   mkdir -p {engine_dir}")
        
        if any("写权限" in issue for issue in issues):
            print(f"2. 修复目录权限:")
            print(f"   chmod 755 {engine_dir}")
            print(f"   或使用 sudo 运行")
        
        if any("磁盘空间" in issue for issue in issues):
            print(f"3. 清理磁盘空间或选择其他位置")
        
        print()
        print("4. 使用改进的转换脚本:")
        print(f"   python tools/convert_onnx_to_trt.py \\")
        print(f"     --onnx {onnx_path} \\")
        print(f"     --engine {engine_path}")
        
        print()
        print("5. 如果问题持续，尝试:")
        print(f"   - 使用 --no-fp16 选项（禁用 FP16）")
        print(f"   - 减少 --workspace 大小")
        print(f"   - 检查 TensorRT 日志获取更详细的错误信息")
    
    return len(issues) == 0


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='诊断 TensorRT 引擎保存失败问题'
    )
    
    parser.add_argument(
        '--onnx',
        type=str,
        required=True,
        help='ONNX 模型路径'
    )
    
    parser.add_argument(
        '--engine',
        type=str,
        required=True,
        help='目标引擎文件路径'
    )
    
    args = parser.parse_args()
    
    # 转换为绝对路径
    onnx_path = os.path.abspath(args.onnx)
    engine_path = os.path.abspath(args.engine)
    
    success = diagnose_trt_issue(onnx_path, engine_path)
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
