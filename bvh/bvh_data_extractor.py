# motion_fk_extractor.py
import torch
import pickle
from typing import List, Tuple, Dict, Any
import util.torch_util as torch_util

# 导入必要的模块（假设这些模块在你的PYTHONPATH中）
import anim.kin_char_model as kin_char_model
import anim.motion_lib as motion_lib
import MOTION_FORGE.polyscope_util as ps_util

class SimpleMotionFKExtractor:
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu"):
        self.device = torch.device(device)

    def load_character_model(self, char_file_path: str) -> kin_char_model.KinCharModel:
        """加载角色模型"""
        char_model = kin_char_model.KinCharModel(self.device)
        char_model.load_char_file(char_file_path)
        return char_model

    def load_motion_lib(self, motion_file_path: str, char_model: kin_char_model.KinCharModel,
                        contact_info: bool = False) -> motion_lib.MotionLib:
        """加载运动库"""
        mlib = motion_lib.MotionLib(
            motion_file_path,
            char_model,
            device=self.device,
            contact_info=contact_info
        )
        return mlib

    def extract_fk_poses(self, mlib: motion_lib.MotionLib, vis_fps: int = 30) -> Dict[str, Any]:
        """
        提取整个运动序列的FK位姿

        Args:
            mlib: 运动库对象
            vis_fps: 可视化帧率，用于确定采样密度

        Returns:
            包含FK位姿信息的字典
        """
        motion_length = mlib._motion_lengths[0].item()
        num_frames = int(round(vis_fps * motion_length))

        # 生成时间序列
        motion_times = torch.linspace(start=0.0, end=motion_length, steps=num_frames, device=self.device, dtype=torch.float32)

        # 使用复用的函数一次性计算所有帧的FK
        print(f"Computing FK for {num_frames} frames...")
        motion_frames = ps_util.compute_motion_frames(motion_times, mlib)

        # 重新组织数据结构，便于访问
        result = {
            "fps": vis_fps,
            "num_frames": num_frames,
            "motion_length": motion_length,
            "body_names": mlib._kin_char_model.get_body_names(),
            "num_bodies": mlib._kin_char_model.get_num_joints(),
            "fk_data": self._organize_frame_data(motion_frames, num_frames), # [list] list中每一个元素代表一帧的数据
        }

        return result

    def _organize_frame_data(self, motion_frames, num_frames: int) -> List[Dict[str, torch.Tensor]]:
        """将批处理的数据重新组织为按帧排列的数据"""
        frame_data_list = []

        for i in range(num_frames): # 每一帧提取出来
            frame_data = {
                "root_pos": motion_frames.root_pos[i],
                "root_rot": motion_frames.root_rot[i],
                "joint_rot": motion_frames.joint_rot[i], # [14, 4] 相对父节点的local旋转，不包括 0 root
                "body_pos": motion_frames.body_pos[i], # [15, 3] 相对world的global位置，包括 0 root pos
                "body_rot": motion_frames.body_rot[i], # [15, 4] 相对world的global旋转，包括 0 root rot
            }
            frame_data_list.append(frame_data)

        return frame_data_list

    def _convert_to_bvh_data(self, fk_result, bvh_output_path):
        # 转成bvh数据，一行代表一帧，一帧内填充对应对应 Channels 的数值。[root_pos(3), root_rot_euler_deg(3), joint_rot_euler_deg(Nx3)]
        # Hint: 检查过已知 frame data joint_rot 14个joint的顺序是 ['abdomen', 'neck', 'right_shoulder', 'right_elbow', 'right_hand', 'left_shoulder', 'left_elbow', 'left_hand', 'right_hip', 'right_knee', 'right_ankle', 'left_hip', 'left_knee', 'left_ankle']
        # Hint: joint_rot 14个joint里面right_hand以及left_hand都是 [0 0 0 1]，手不旋转无用数据，剔除掉以后还有[12, 2]
        # Hint: 检查过已知 bvh里面的12个joint 顺序是 joint names  ['Torso', 'Head', 'RightUpperArm', 'RightLowerArm', 'LeftUpperArm', 'LeftLowerArm', 'RightThigh', 'RightShin', 'RightFoot', 'LeftThigh', 'LeftShin', 'LeftFoot']
        # Hint: bvh里面的12个joint 顺序是和上面一一对应的
        body_names = fk_result["body_names"]
        joint_names_in_rot = body_names[1:]  # 去掉第一个pelvis
        # 需要保留的关节索引（剔除right_hand和left_hand）
        keep_indices = [i for i, name in enumerate(joint_names_in_rot) if name not in ["right_hand", "left_hand"]]

        # 准备BVH数据行
        bvh_lines = []
        # ! 添加运动数据
        bvh_lines.append("MOTION")
        bvh_lines.append(f"Frames: {fk_result['num_frames']}")
        bvh_lines.append(f"Frame Time: {1.0 / fk_result['fps']:.6f}")

        # ! 处理每一帧数据
        for frame_idx, frame_data in enumerate(fk_result["fk_data"]):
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

            # 将当前帧数据添加到BVH行中
            bvh_lines.append(" ".join(frame_values))

        # 保存BVH文件
        with open(bvh_output_path, "w") as f:
            f.write("\n".join(bvh_lines))
        print(f"BVH file saved successfully: {bvh_output_path}")
        print(f"Total frames: {fk_result['num_frames']}")
        print(f"Channels per frame: {len(frame_values)}")

# 使用示例
def main():
    # 初始化提取器
    extractor = SimpleMotionFKExtractor()

    # 文件路径
    char_file_path = "../data/assets/humanoid.xml"  # 替换为实际的角色文件路径
    motion_file_path = "/home/zerluo/Downloads/initial/climbing/climbing_up_down_terrain_001_opt_compatible.pkl"   # 替换为实际的运动文件路径
    output_path = "output_fk_data.bvh"

    try:
        # 1. 加载角色模型
        print("Loading character model...")
        char_model = extractor.load_character_model(char_file_path)

        # 2. 加载运动数据
        print("Loading motion data...")
        mlib = extractor.load_motion_lib(motion_file_path, char_model, contact_info=False)

        # 3. 提取FK位姿
        print("Extracting FK poses...")
        fk_result = extractor.extract_fk_poses(mlib, vis_fps=30)

        # 4. 转成bvh格式的数据并保存结果
        print("Converting FK data to BVH form...")
        extractor._convert_to_bvh_data(fk_result, output_path)

        # 5. 打印统计信息
        print("\nExtraction completed:")
        print(f"  - Motion length: {fk_result['motion_length']:.2f}s")
        print(f"  - Number of frames: {fk_result['num_frames']}")
        print(f"  - Number of bodies: {fk_result['num_bodies']}")
        print(f"  - Body names: {fk_result['body_names']}")

    except Exception as e:
        print(f"Error during FK extraction: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()