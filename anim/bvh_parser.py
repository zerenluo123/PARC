from bvh import Bvh
import numpy as np

# 1. 读取BVH文件（若为txt格式，直接按文本读取）
# with open("./gap_001.bvh", "r") as f:
with open("./humanoid_converted.bvh", "r") as f:
    bvh_data = Bvh(f.read())

# 2. 解析骨架关系（层级结构、关节属性）
print("=== 骨架关节层级与属性 ===")
# 遍历所有关节，获取名称、父关节、OFFSET、CHANNELS
total_channel_count = 0  # 新增：总通道数计数器

for joint_name in bvh_data.get_joints_names():
    # 父关节名称
    parent_joint = bvh_data.joint_parent(joint_name)
    # 关节相对于父关节的偏移量（OFFSET）
    offset = bvh_data.joint_offset(joint_name)  # 返回 (x, y, z) 元组
    # 关节的运动通道（CHANNELS）
    channels = bvh_data.joint_channels(joint_name)  # 返回通道列表，如 ['Xposition', 'Yposition', ...]
    # 通道数量
    channel_count = len(channels)
    total_channel_count += channel_count  # 累加每个关节的通道数

    print(f"关节名称：{joint_name}")
    print(f"  父关节：{parent_joint if parent_joint else '无（根关节）'}")
    print(f"  OFFSET：{offset}")
    print(f"  CHANNELS：{channels}（共{channel_count}个）")
    print("-" * 50)

# 3. 解析运动数据（每帧元素数量、数值）
print("\n=== 运动数据信息 ===")
# 总帧数（对应文档中 Frames: 3952）
total_frames = bvh_data.nframes
# 帧率（1 / Frame Time，文档中 Frame Time: 0.008333 → ~120 FPS）
frame_rate = 1.0 / bvh_data.frame_time
# 每帧数据的总元素数（等于所有关节的通道数总和）
frame_channel_count = total_channel_count
print(f"总帧数：{total_frames}")
print(f"帧率：{frame_rate:.2f} FPS（Frame Time: {bvh_data.frame_time}s）")
print(f"每帧元素数：{frame_channel_count}（与骨架通道总数一致）")

# 读取指定帧的运动数据（示例：第0帧、第100帧）
# 方式1：按帧索引读取，返回列表（顺序与关节CHANNELS顺序一致）
frame_0_data = bvh_data.frames[0]  # 第0帧数据（列表长度=frame_channel_count）
frame_100_data = bvh_data.frames[100]  # 第100帧数据
print(f"\n第0帧前10个元素：{frame_0_data[:10]}")  # 打印前10个元素（根关节Hips的6通道+Spine的3通道+...）

# 方式2：转换为NumPy数组（便于批量处理，如计算运动轨迹、滤波等）
motion_array = np.array(bvh_data.frames, dtype=float)  # shape: (total_frames, frame_channel_count)
print(f"\n运动数据数组形状：{motion_array.shape}")  # 输出 (总帧数, 总通道数)

# 验证：检查第一帧的数据长度是否与计算的总通道数一致
print(f"验证 - 第一帧实际数据长度：{len(frame_0_data)}")
print(f"验证 - 计算得到的总通道数：{frame_channel_count}")
print(f"验证结果：{'一致' if len(frame_0_data) == frame_channel_count else '不一致'}")