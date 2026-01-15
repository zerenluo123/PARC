import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import sys
from pathlib import Path

class BVHParser:
    """手动解析BVH文件的类，不依赖外部库的特定方法"""
    def __init__(self, file_path):
        self.file_path = file_path
        self.root = None
        self.joints = {}  # 存储关节信息: {名称: {offset, children, channels}}
        self.frames = []
        self.frame_time = 0.033333

        self._parse_file()

    def _parse_file(self):
        """解析BVH文件内容"""
        with open(self.file_path, 'r') as f:
            lines = [line.strip() for line in f if line.strip()]

        index = 0

        # 解析层次结构
        if lines[index] != 'HIERARCHY':
            raise ValueError("Invalid BVH file: Expected 'HIERARCHY' at start")
        index += 1

        # 解析根关节
        if lines[index].startswith('ROOT'):
            self.root = lines[index].split()[1]
            index += 1
            index = self._parse_joint(self.root, lines, index, None)
        else:
            raise ValueError("Invalid BVH file: Expected 'ROOT' after HIERARCHY")


        print("joint names ", self.get_joints_names())

        # 解析运动数据
        if index < len(lines) and lines[index] == 'MOTION':
            index += 1
            if index < len(lines) and lines[index].startswith('Frames:'):
                frames_count = int(lines[index].split(':')[1].strip())
                index += 1

            if index < len(lines) and lines[index].startswith('Frame Time:'):
                self.frame_time = float(lines[index].split(':')[1].strip())
                index += 1

            # 读取帧数据
            for i in range(index, len(lines)):
                frame_data = list(map(float, lines[i].split()))
                self.frames.append(frame_data)

    def _parse_joint(self, joint_name, lines, index, parent):
        """递归解析关节信息"""
        if lines[index] != '{':
            raise ValueError(f"Expected '{'{'}' after joint {joint_name}")
        index += 1

        self.joints[joint_name] = {
            'offset': None,
            'channels': [],
            'children': [],
            'parent': parent
        }

        # 解析关节属性
        while index < len(lines) and lines[index] != '}':
            parts = lines[index].split()
            if not parts:
                index += 1
                continue

            if parts[0] == 'OFFSET':
                self.joints[joint_name]['offset'] = tuple(map(float, parts[1:4]))
                index += 1
            elif parts[0] == 'CHANNELS':
                channel_count = int(parts[1])
                self.joints[joint_name]['channels'] = parts[2:2+channel_count]
                index += 1
            elif parts[0] in ('JOINT', 'End'):
                if parts[0] == 'JOINT':
                    child_name = parts[1]
                    self.joints[joint_name]['children'].append(child_name)
                    index = self._parse_joint(child_name, lines, index + 1, joint_name)
                else:  # End Site
                    index += 1  # 跳过 'Site'
                    if lines[index] == '{':
                        index += 1
                        # 解析End Site的OFFSET
                        if lines[index].startswith('OFFSET'):
                            offset = tuple(map(float, lines[index].split()[1:4]))
                            end_name = f"{joint_name}_end"
                            self.joints[end_name] = {
                                'offset': offset,
                                'channels': [],
                                'children': [],
                                'parent': joint_name
                            }
                            self.joints[joint_name]['children'].append(end_name)
                            index += 1
                        if lines[index] == '}':
                            index += 1
            else:
                index += 1

        if index < len(lines) and lines[index] == '}':
            index += 1

        return index

    def get_joints_names(self):
        """获取所有关节名称"""
        return list(self.joints.keys())

    def get_joint_children(self, joint_name):
        """获取关节的子关节"""
        return self.joints[joint_name]['children'] if joint_name in self.joints else []

    def get_joint_offset(self, joint_name):
        """获取关节的偏移量"""
        return self.joints[joint_name]['offset'] if joint_name in self.joints else (0, 0, 0)

def calculate_joint_positions(bvh_parser, frame=0):
    """计算所有关节的位置"""
    positions = {}

    # 递归计算关节位置
    def compute_position(joint, parent_pos):
        # 获取关节偏移量
        x, y, z = bvh_parser.get_joint_offset(joint)
        # 计算世界坐标位置
        pos = (parent_pos[0] + x, parent_pos[1] + y, parent_pos[2] + z)
        positions[joint] = pos

        # 递归计算子关节
        for child in bvh_parser.get_joint_children(joint):
            compute_position(child, pos)

    # 根关节位置
    root_joint = bvh_parser.root
    root_pos = (0, 0, 0)

    # 如果有帧数据，使用根关节的位置通道
    if frame < len(bvh_parser.frames) and bvh_parser.frames:
        frame_data = bvh_parser.frames[frame]
        root_channels = bvh_parser.joints[root_joint]['channels']
        # 提取位置通道值
        pos_indices = []
        for i, channel in enumerate(root_channels):
            if channel in ['Xposition', 'Yposition', 'Zposition']:
                pos_indices.append(i)

        if len(pos_indices) >= 3:
            root_pos = (
                frame_data[pos_indices[0]],
                frame_data[pos_indices[1]],
                frame_data[pos_indices[2]]
            )

    # 从根关节开始计算
    compute_position(root_joint, root_pos)
    return positions

def plot_skeleton(ax, joints, bvh_parser, root_joint):
    """绘制骨架结构"""
    # 绘制当前关节与子关节的连接
    for child in bvh_parser.get_joint_children(root_joint):
        x1, y1, z1 = joints[root_joint]
        x2, y2, z2 = joints[child]

        # 绘制骨骼
        ax.plot([x1, x2], [y1, y2], [z1, z2], 'b-', linewidth=2)

        # 递归绘制子关节
        plot_skeleton(ax, joints, bvh_parser, child)

    # 绘制关节点
    x, y, z = joints[root_joint]
    ax.scatter(x, y, z, c='r', s=50)

    # 显示关节名称（简化显示）
    joint_label = root_joint.split('_')[-1]
    if joint_label.startswith('end'):
        joint_label = 'End'
    ax.text(x, y, z, joint_label, fontsize=8)

def visualize_bvh(bvh_file):
    """可视化BVH文件的骨架"""
    # 加载并解析BVH数据
    bvh_parser = BVHParser(bvh_file)

    # 计算关节位置（使用第0帧）
    frame = 0
    if len(bvh_parser.frames) > 0 and frame >= len(bvh_parser.frames):
        frame = len(bvh_parser.frames) - 1
    joints = calculate_joint_positions(bvh_parser, frame)

    # 创建3D图形
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制骨架
    plot_skeleton(ax, joints, bvh_parser, bvh_parser.root)

    # 设置坐标轴标签
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    # 设置标题
    ax.set_title(f'BVH Skeleton Visualization: {Path(bvh_file).name}')

    # 调整坐标轴比例
    all_coords = np.array(list(joints.values()))
    if len(all_coords) > 0:
        max_range = np.array([
            all_coords[:,0].max() - all_coords[:,0].min(),
            all_coords[:,1].max() - all_coords[:,1].min(),
            all_coords[:,2].max() - all_coords[:,2].min()
        ]).max() / 2.0

        mid_x = (all_coords[:,0].max() + all_coords[:,0].min()) / 2.0
        mid_y = (all_coords[:,1].max() + all_coords[:,1].min()) / 2.0
        mid_z = (all_coords[:,2].max() + all_coords[:,2].min()) / 2.0

        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)

    plt.show()

if __name__ == "__main__":
    # 检查是否提供了BVH文件路径
    if len(sys.argv) != 2:
        print("用法: python bvh_visualizer.py <bvh_file_path>")
        print("示例: python bvh_visualizer.py skeleton.bvh")
        sys.exit(1)

    bvh_file_path = sys.argv[1]

    # 检查文件是否存在
    if not Path(bvh_file_path).exists():
        print(f"错误: 文件 '{bvh_file_path}' 不存在")
        sys.exit(1)

    # 安装所需库的提示
    try:
        import matplotlib
    except ImportError:
        print("请先安装所需库:")
        print("pip install matplotlib numpy")
        sys.exit(1)

    # 可视化BVH文件
    visualize_bvh(bvh_file_path)
