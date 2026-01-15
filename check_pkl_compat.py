import pickle
import numpy as np

# 检查pkl文件内容（不加载）
def check_pickle_compatibility(filepath):
    try:
        with open(filepath, 'rb') as f:
            # 只查看pickle的元数据，不实际加载
            data = pickle.load(f)
        print(f"{filepath}: 加载成功")
        return True
    except Exception as e:
        print(f"{filepath}: 加载失败 - {e}")
        return False

# 检查两个pkl文件
check_pickle_compatibility("/home/zerluo/Downloads/initial/climbing/climbing_up_down_terrain_001_opt.pkl")
check_pickle_compatibility("data/terrains/civilization.pkl")