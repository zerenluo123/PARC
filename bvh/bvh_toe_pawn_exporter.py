import os
from anim.kin_char_model import KinCharModel, JointType
import torch
import util.torch_util as torch_util

# 导入提取器相关的模块
import anim.motion_lib as motion_lib
import MOTION_FORGE.polyscope_util as ps_util

HEAD_END_OFFSET = [0.0000, 0.0000, 22.2500] # [cm]
FOOT_END_OFFSET = [16.0000, 0.0000, -5.0000] # [cm]
TOE_END_OFFSET = [5.0000, 0.0000, 0.0000] # [cm] 在脚的末端还要加一个toe的offset
LEFT_PAWN_END_OFFSET = [0.0000, 10.0000, 0.0000] # [cm] TODO: 在手的末端还要加一个pawn的offset
RIGHT_PAWN_END_OFFSET = [0.0000, -10.0000, 0.0000] # [cm] TODO: 在手的末端还要加一个pawn的offset

class BVHConverter:
    def __init__(self, char_model):
        self.char_model = char_model
        self.bvh_lines = []

    def generate_bvh_hierarchy(self):
        """生成BVH层次结构"""
        self.bvh_lines = ["HIERARCHY"]

        # 从根节点开始递归构建
        self._build_hierarchy(0, 0)

        return "\n".join(self.bvh_lines)

    def _convert_body_name(self, body_name):
        """将body名称转换为驼峰命名法"""
        # 分割下划线，每个单词首字母大写，然后连接
        parts = body_name.split('_')
        camel_case_name = ''.join(part.capitalize() for part in parts)
        return camel_case_name

    def _get_body_info(self, body_id):
        """获取body的详细信息"""
        body_name = self.char_model.get_body_name(body_id)
        converted_name = self._convert_body_name(body_name)

        # 判断body类型
        body_type = "normal"
        if "head" in body_name.lower():
            body_type = "head"
        elif "hand" in body_name.lower():
            body_type = "hand"
        elif "foot" in body_name.lower():
            body_type = "foot"

        return converted_name, body_type

    def _build_hierarchy(self, body_id, indent_level):
        """递归构建BVH层次结构"""
        indent = "    " * indent_level  # 使用4个空格作为缩进

        converted_name, body_type = self._get_body_info(body_id)

        # 判断节点类型
        if body_id == 0:
            # 根节点
            self.bvh_lines.append(f"{indent}ROOT {converted_name}")
        else:
            # 普通关节
            self.bvh_lines.append(f"{indent}JOINT {converted_name}")

        self.bvh_lines.append(f"{indent}{{")

        # 计算偏移量
        offset = self._calculate_offset(body_id)
        self.bvh_lines.append(
            f"{indent}    OFFSET {offset[0]:.6f} {offset[1]:.6f} {offset[2]:.6f}"
        )

        # 获取通道信息
        channels = self._get_channels(body_id)
        if channels:
            channels_str = " ".join(channels)
            self.bvh_lines.append(
                f"{indent}    CHANNELS {len(channels)} {channels_str}"
            )

        # 递归处理子节点
        children = self._get_children(body_id)

        # 检查当前body是否有关节
        has_joint = self._has_joint(body_id)

        # 特殊处理：如果是脚关节，添加Toe关节而不是End Site
        if body_type == "foot" and has_joint:
            self._add_toe_joint(body_id, indent_level + 1)
        # 特殊处理：如果是前臂关节，添加Hand关节而不是End Site
        elif "lower_arm" in self.char_model.get_body_name(body_id).lower() and has_joint:
            self._add_hand_joint(body_id, indent_level + 1)
        else:
            # 正常处理子节点
            for child_id in children:
                # 如果子节点没有关节，则作为End Site处理
                if not self._has_joint(child_id):
                    # self._add_end_site(child_id, indent_level + 1)
                    # 对于lower_arm的子节点hand，我们会在_add_hand_joint中处理，所以这里跳过
                    if "hand" not in self.char_model.get_body_name(child_id).lower():
                        self._add_end_site(child_id, indent_level + 1)
                else:
                    self._build_hierarchy(child_id, indent_level + 1)

            # 如果没有子节点且不是根节点，添加End Site
            if not children and body_id != 0 and has_joint:  # 根节点不加End Site
                self._add_end_site(body_id, indent_level + 1, body_type)

        self.bvh_lines.append(f"{indent}}}")

    def _add_hand_joint(self, lower_arm_body_id, indent_level):
        """为前臂关节添加手关节"""
        indent = "    " * indent_level
        lower_arm_name = self.char_model.get_body_name(lower_arm_body_id)

        # 确定是左手还是右手
        if "left" in lower_arm_name.lower():
            hand_name = "LeftHand"
            pawn_offset = LEFT_PAWN_END_OFFSET
        else:
            hand_name = "RightHand"
            pawn_offset = RIGHT_PAWN_END_OFFSET

        self.bvh_lines.append(f"{indent}JOINT {hand_name}")
        self.bvh_lines.append(f"{indent}{{")

        # Hand关节的偏移量 - 使用前臂到手部的偏移
        hand_offset = self._calculate_hand_offset(lower_arm_body_id)
        self.bvh_lines.append(
            f"{indent}    OFFSET {hand_offset[0]:.6f} {hand_offset[1]:.6f} {hand_offset[2]:.6f}"
        )

        # Hand关节有3个旋转通道
        self.bvh_lines.append(f"{indent}    CHANNELS 3 Zrotation Yrotation Xrotation")

        # Hand关节的End Site使用PAWN_END_OFFSET
        self.bvh_lines.append(f"{indent}    End Site")
        self.bvh_lines.append(f"{indent}    {{")
        self.bvh_lines.append(
            f"{indent}        OFFSET {pawn_offset[0]:.6f} {pawn_offset[1]:.6f} {pawn_offset[2]:.6f}"
        )
        self.bvh_lines.append(f"{indent}    }}")
        self.bvh_lines.append(f"{indent}}}")

    def _add_toe_joint(self, foot_body_id, indent_level):
        """为脚关节添加Toe关节"""
        indent = "    " * indent_level
        foot_name = self.char_model.get_body_name(foot_body_id)

        # 确定是左脚还是右脚
        if "left" in foot_name.lower():
            toe_name = "LeftToe"
        else:
            toe_name = "RightToe"

        self.bvh_lines.append(f"{indent}JOINT {toe_name}")
        self.bvh_lines.append(f"{indent}{{")

        # Toe关节的偏移量使用原来的FOOT_END_OFFSET
        self.bvh_lines.append(
            f"{indent}    OFFSET {FOOT_END_OFFSET[0]:.6f} {FOOT_END_OFFSET[1]:.6f} {FOOT_END_OFFSET[2]:.6f}"
        )

        # Toe关节有3个旋转通道
        self.bvh_lines.append(f"{indent}    CHANNELS 3 Zrotation Yrotation Xrotation")

        # Toe关节的End Site使用TOE_END_OFFSET
        self.bvh_lines.append(f"{indent}    End Site")
        self.bvh_lines.append(f"{indent}    {{")
        self.bvh_lines.append(
            f"{indent}        OFFSET {TOE_END_OFFSET[0]:.6f} {TOE_END_OFFSET[1]:.6f} {TOE_END_OFFSET[2]:.6f}"
        )
        self.bvh_lines.append(f"{indent}    }}")
        self.bvh_lines.append(f"{indent}}}")

    def _add_end_site(self, body_id, indent_level, body_type=None):
        """添加End Site"""
        indent = "    " * indent_level
        self.bvh_lines.append(f"{indent}    End Site")
        self.bvh_lines.append(f"{indent}    {{")

        # 根据body类型计算End Site偏移量
        if body_type == "head":
            end_offset = HEAD_END_OFFSET
        elif body_type == "foot":
            end_offset = FOOT_END_OFFSET
        else:
            # 使用该body的偏移量作为End Site的偏移量
            end_offset = self._calculate_offset(body_id)

        self.bvh_lines.append(
            f"{indent}        OFFSET {end_offset[0]:.6f} {end_offset[1]:.6f} {end_offset[2]:.6f}"
        )
        self.bvh_lines.append(f"{indent}    }}")

    def _has_joint(self, body_id):
        """检查body是否有关节"""
        if body_id == 0:
            return True  # 根节点总是有freejoint

        joint = self.char_model.get_joint(body_id)
        return joint is not None and joint.joint_type != JointType.FIXED

    def _calculate_hand_offset(self, lower_arm_body_id):
        """计算从前臂到手部的偏移量"""
        children = self._get_children(lower_arm_body_id)
        for child_id in children:
            child_name = self.char_model.get_body_name(child_id)
            if "hand" in child_name.lower():
                # 返回手部相对于前臂的偏移
                return self._calculate_offset(child_id)

        # 如果没有找到hand子节点，使用默认偏移
        return [0.0, 0.0, 0.0]

    def _calculate_offset(self, body_id):
        """计算关节偏移量"""
        if body_id == 0:
            return [0.0, 0.0, 0.0]

        # 使用local_translation作为偏移
        local_trans = self.char_model._local_translation[body_id]
        local_trans *= 100 # ! m to cm
        return local_trans.cpu().numpy()

    def _get_channels(self, body_id):
        """获取关节通道信息"""
        if body_id == 0:
            # 根节点：6个自由度（3平移 + 3旋转）
            return ["Xposition", "Yposition", "Zposition", "Zrotation", "Yrotation", "Xrotation"]

        joint = self.char_model.get_joint(body_id)

        if joint.joint_type == JointType.HINGE:
            # 单自由度铰链关节
            return ["Zrotation", "Yrotation", "Xrotation"]
        elif joint.joint_type == JointType.SPHERICAL:
            # 球关节：3个自由度
            return ["Zrotation", "Yrotation", "Xrotation"]
        elif joint.joint_type == JointType.FIXED:
            # 固定关节：无自由度
            return ["Zrotation", "Yrotation", "Xrotation"]
        elif joint.joint_type == JointType.ROOT:
            # 根节点已经在上面处理
            return []
        else:
            assert(False), "Unsupported joint type: {:s}".format(joint.joint_type)

    def _get_children(self, body_id):
        """获取子节点ID列表"""
        children = []
        num_bodies = self.char_model.get_num_joints()

        for i in range(num_bodies):
            if self.char_model.get_parent_id(i) == body_id:
                children.append(i)

        return children

    def _extract_motion_data(self, motion_file_path, vis_fps=120):
        """从运动文件中提取运动数据"""
        try:
            # 加载运动库
            mlib = motion_lib.MotionLib(
                motion_file_path,
                self.char_model,
                device='cpu',
                contact_info=False
            )

            motion_length = mlib._motion_lengths[0].item()
            num_frames = int(round(vis_fps * motion_length))

            # 生成时间序列
            motion_times = torch.linspace(start=0.0, end=motion_length, steps=num_frames, device='cpu', dtype=torch.float32)

            # 计算所有帧的FK
            print(f"Computing FK for {num_frames} frames...")
            motion_frames = ps_util.compute_motion_frames(motion_times, mlib)

            # 组织运动数据
            motion_data = {
                "fps": vis_fps,
                "num_frames": num_frames,
                "motion_length": motion_length,
                "body_names": self.char_model.get_body_names(),
                "num_bodies": self.char_model.get_num_joints(),
                "fk_data": self._organize_frame_data(motion_frames, num_frames),
            }

            return motion_data

        except Exception as e:
            print(f"Error extracting motion data: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _organize_frame_data(self, motion_frames, num_frames):
        """将批处理的数据重新组织为按帧排列的数据"""
        frame_data_list = []

        for i in range(num_frames):
            frame_data = {
                "root_pos": motion_frames.root_pos[i],
                "root_rot": motion_frames.root_rot[i],
                "joint_rot": motion_frames.joint_rot[i],  # [14, 4] 相对父节点的local旋转，不包括 0 root
                "body_pos": motion_frames.body_pos[i],    # [15, 3] 相对world的global位置，包括 0 root pos
                "body_rot": motion_frames.body_rot[i],    # [15, 4] 相对world的global旋转，包括 0 root rot
            }
            frame_data_list.append(frame_data)

        return frame_data_list

    def _format_motion_data(self, motion_data):
        """格式化运动数据为BVH格式"""
        # 获取关节名称和需要保留的关节索引
        body_names = motion_data["body_names"]
        joint_names_in_rot = body_names[1:]  # 去掉第一个pelvis
        # 需要保留的关节索引（这里不需剔除right_hand和left_hand，保留其0 0 0 1）
        keep_indices = [i for i, name in enumerate(joint_names_in_rot) if name not in []]

        # 获取保留的关节名称
        filtered_joint_names = [joint_names_in_rot[i] for i in keep_indices]

        # 确定Toe关节应该插入的位置。找到RightFoot和LeftFoot在过滤后关节列表中的位置
        right_foot_index = None
        left_foot_index = None

        for i, name in enumerate(filtered_joint_names):
            if "right" in name.lower() and "foot" in name.lower(): # 名字中带 right 和 foot
                right_foot_index = i
            elif "left" in name.lower() and "foot" in name.lower(): # 名字中带 left 和 foot
                left_foot_index = i

        bvh_lines = []
        bvh_lines.append("MOTION")
        bvh_lines.append(f"Frames: {motion_data['num_frames']}")
        bvh_lines.append(f"Frame Time: {1.0 / motion_data['fps']:.6f}")

        # 处理每一帧数据
        for frame_data in motion_data["fk_data"]:
            frame_values = []

            # 根节点位置 (3个值)
            root_pos = frame_data["root_pos"].cpu().numpy() * 100.0  # 米转厘米
            frame_values.extend([f"{root_pos[0]:.6f}", f"{root_pos[1]:.6f}", f"{root_pos[2]:.6f}"])

            # 根节点旋转 - 转换为欧拉角(度) (3个值)
            root_rot_quat = frame_data["root_rot"].cpu()
            root_rot_euler_rad = torch_util.quat_to_euler_zyx(root_rot_quat)
            root_rot_euler_deg = torch.rad2deg(root_rot_euler_rad).numpy()
            frame_values.extend([f"{root_rot_euler_deg[0]:.6f}", f"{root_rot_euler_deg[1]:.6f}", f"{root_rot_euler_deg[2]:.6f}"])

            # 关节旋转 - 过滤并转换为欧拉角(度)
            joint_rot = frame_data["joint_rot"].cpu()
            # 过滤掉手部关节
            filtered_joint_rot = joint_rot[keep_indices]
            # 将每个关节的四元数转换为欧拉角
            for joint_idx in range(filtered_joint_rot.shape[0]):
                joint_quat = filtered_joint_rot[joint_idx]
                joint_euler_rad = torch_util.quat_to_euler_zyx(joint_quat)
                joint_euler_deg = torch.rad2deg(joint_euler_rad).numpy()
                frame_values.extend([f"{joint_euler_deg[0]:.6f}", f"{joint_euler_deg[1]:.6f}", f"{joint_euler_deg[2]:.6f}"])

                # 在RightFoot之后插入RightToe数据
                if right_foot_index is not None and joint_idx == right_foot_index:
                    frame_values.extend(["0.000000", "0.000000", "0.000000"])  # RightToe旋转
                # 在LeftFoot之后插入LeftToe数据
                if left_foot_index is not None and joint_idx == left_foot_index:
                    frame_values.extend(["0.000000", "0.000000", "0.000000"])  # LeftToe旋转

            # 将当前帧数据添加到BVH行中
            bvh_lines.append(" ".join(frame_values))

        return "\n".join(bvh_lines)

    def save_bvh(self, hierarchy, output_file, motion_file_path=None):
        """保存完整的BVH文件"""
        motion_data = None
        if motion_file_path and os.path.exists(motion_file_path):
            print(f"Extracting motion data from: {motion_file_path}")
            motion_data = self._extract_motion_data(motion_file_path)

        motion_section = self._format_motion_data(motion_data)
        bvh_content = f"{hierarchy}\n{motion_section}"

        with open(output_file, 'w') as f:
            f.write(bvh_content)

        print(f"BVH文件已保存到: {output_file}")
        if motion_data:
            print(f"包含 {motion_data['num_frames']} 帧运动数据")
        else:
            print("仅包含骨架结构，无运动数据")

def convert_mujoco_to_bvh(xml_file, output_bvh, motion_file_path=None):
    """主转换函数"""
    # 创建KinCharModel并加载XML文件
    char_model = KinCharModel(device='cpu')
    char_model.load_char_file(xml_file)

    # 创建BVH转换器
    converter = BVHConverter(char_model)

    # 生成并显示HIERARCHY
    hierarchy = converter.generate_bvh_hierarchy()
    print("BVH HIERARCHY:")
    print(hierarchy)
    print("*"*50)

    # 保存BVH文件
    converter.save_bvh(hierarchy, output_bvh, motion_file_path)

    return True

def main():
    # 使用示例
    xml_file = "../data/assets/humanoid.xml"  # 输入的MuJoCo XML文件
    motion_file = "/home/zerluo/Downloads/initial/misc_mdm/mdm_climb_run_platform_down_left_curl_dm_compatible.pkl"  # 运动数据文件（可选）

    bvh_dir = "bvh_files"
    os.makedirs(bvh_dir, exist_ok=True)
    pkl_filename = os.path.basename(motion_file)  # 获取文件名，如 "climbing_up_down_terrain_001_opt_compatible.pkl"
    bvh_filename = os.path.splitext(pkl_filename)[0] + "_toe_hand.bvh"
    output_bvh = os.path.join(bvh_dir, bvh_filename)

    if not os.path.exists(xml_file):
        print(f"错误: 找不到文件 {xml_file}")
        return

    success = convert_mujoco_to_bvh(xml_file, output_bvh, motion_file)

    if success:
        print("转换成功！")
    else:
        print("转换失败！")

if __name__ == "__main__":
    main()