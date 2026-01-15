import pickle
import sys
import numpy as np

def fix_numpy_compatibility():
    """修复NumPy模块路径兼容性"""
    try:
        import numpy.core as numpy_core
        # 映射新的模块路径到旧的
        sys.modules['numpy._core'] = numpy_core
        sys.modules['numpy._core.multiarray'] = numpy_core.multiarray
        sys.modules['numpy._core.umath'] = numpy_core.umath
        sys.modules['numpy._core._multiarray_umath'] = numpy_core._multiarray_umath
        return True
    except Exception as e:
        print(f"修复NumPy兼容性时出错: {e}")
        return False

def convert_pickle_file(input_path, output_path=None):
    """
    将NumPy 2.0+创建的pickle文件转换为与NumPy 1.24.4兼容的格式

    Parameters:
    - input_path: 输入的pkl文件路径
    - output_path: 输出的pkl文件路径，如果为None则在原文件名后加'_compatible'
    """
    if output_path is None:
        import os
        base, ext = os.path.splitext(input_path)
        output_path = f"{base}_compatible{ext}"

    print(f"当前NumPy版本: {np.__version__}")
    print(f"转换文件: {input_path} -> {output_path}")

    try:
        # 首先尝试正常加载
        print("尝试加载原始文件...")
        with open(input_path, 'rb') as f:
            data = pickle.load(f)
        print("✓ 原始文件加载成功，无需转换")
        return True

    except ModuleNotFoundError as e:
        if 'numpy._core' in str(e):
            print("检测到NumPy 2.0兼容性问题，开始修复...")

            # 应用兼容性修复
            if not fix_numpy_compatibility():
                print("✗ 无法修复NumPy兼容性")
                return False

            try:
                # 使用修复后的环境重新加载
                with open(input_path, 'rb') as f:
                    data = pickle.load(f)
                print("✓ 使用兼容性修复成功加载数据")

                # 用当前环境重新保存（与NumPy 1.24.4兼容）
                with open(output_path, 'wb') as f:
                    pickle.dump(data, f)
                print(f"✓ 成功转换并保存到: {output_path}")
                return True

            except Exception as e:
                print(f"✗ 转换过程中出错: {e}")
                return False
        else:
            print(f"✗ 其他模块错误: {e}")
            return False

    except Exception as e:
        print(f"✗ 加载文件时出错: {e}")
        return False

def batch_convert_pickle(file_list):
    """批量转换多个文件"""
    results = {}
    for input_file in file_list:
        print(f"\n{'='*50}")
        success = convert_pickle_file(input_file)
        results[input_file] = success
        print(f"{'='*50}")

    print("\n转换结果汇总:")
    for file, success in results.items():
        status = "✓ 成功" if success else "✗ 失败"
        print(f"  {file}: {status}")

    return results

if __name__ == "__main__":
    # 单个文件转换
    input_file = "/home/zerluo/Downloads/initial/platform/beyond_platform_004.pkl"
    output_file = "/home/zerluo/Downloads/initial/platform/beyond_platform_004_compatible.pkl"

    # 执行转换
    success = convert_pickle_file(input_file, output_file)

    if success:
        print("\n🎉 转换完成！")
        print(f"请在你的代码中使用新文件: {output_file}")

        # 验证新文件
        print("\n验证新文件...")
        try:
            with open(output_file, 'rb') as f:
                test_data = pickle.load(f)
            print("✓ 新文件验证成功，可以正常加载")
        except Exception as e:
            print(f"✗ 新文件验证失败: {e}")
    else:
        print("\n❌ 转换失败")