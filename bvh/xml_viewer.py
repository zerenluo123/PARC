import mujoco
import glfw
import numpy as np
import xml.etree.ElementTree as ET

def main(xml_path):
    # 读取并修改XML，添加缺失的grid材质
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # 添加材质定义
    asset = ET.SubElement(root, "asset")
    material = ET.SubElement(asset, "material")
    material.set("name", "grid")
    material.set("rgba", "0.9 0.9 0.9 1")  # 灰色地板

    # 转换为字符串并加载模型
    xml_string = ET.tostring(root, encoding='unicode')
    model = mujoco.MjModel.from_xml_string(xml_string)
    data = mujoco.MjData(model)

    # 打印模型信息用于调试
    print(f"Number of bodies: {model.nbody}")
    print(f"Number of joints: {model.njnt}")
    print(f"Number of geometry: {model.ngeom}")
    print("Body names:", [model.body(i).name for i in range(model.nbody)])
    print("Joint names:", [model.joint(i).name for i in range(model.njnt)])
    print("Geometry names:", [model.geom(i).name for i in range(model.ngeom)])

    # 设置重力和初始姿态
    model.opt.gravity = [0, 0, -9.81]
    data.qpos[2] = 1.2  # 骨盆高度
    data.qpos[7] = 0.3  # 右髋关节角度
    data.qpos[21] = -0.3  # 左髋关节角度（对称）

    # 初始化GLFW
    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW")

    window = glfw.create_window(1280, 720, "Humanoid Visualization", None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("Failed to create GLFW window")

    glfw.make_context_current(window)
    glfw.swap_interval(1)

    # 相机设置
    cam = mujoco.MjvCamera()
    opt = mujoco.MjvOption()
    cam.distance = 4.0
    cam.azimuth = 45
    cam.elevation = -30
    cam.lookat = np.array([0.0, 0.0, 1.0])

    # 启用标签显示 - 使用正确的枚举值
    opt.frame = mujoco.mjtFrame.mjFRAME_BODY  # 显示连杆名称

    # 先打印可用的枚举值来调试
    print("Available mjtLabel values:")
    for attr in dir(mujoco.mjtLabel):
        if not attr.startswith('_'):
            print(f"  {attr}")

    # 尝试不同的标签枚举值
    try:
        # 尝试常见的枚举值名称
        opt.label = mujoco.mjtLabel.mjLABEL_ALL
    except AttributeError:
        try:
            # opt.label = mujoco.mjtLabel.mjLABEL_BODY | mujoco.mjtLabel.mjLABEL_JOINT
            opt.label = mujoco.mjtLabel.mjLABEL_BODY
            # opt.label = mujoco.mjtLabel.mjLABEL_JOINT
            # opt.label = mujoco.mjtLabel.mjLABEL_GEOM
            print("Using built-in value for labels")
        except AttributeError:
            # 如果以上都不行，使用数值
            opt.label = 1  # 通常1表示显示所有标签
            print("Using numerical value for labels")

    # 场景初始化
    scene = mujoco.MjvScene(model, maxgeom=10000)
    context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)

    # 鼠标交互变量
    mouse_press = False
    last_x, last_y = 0, 0
    translate_speed = 0.01
    rotate_speed = 0.5
    zoom_speed = 0.1

    # 鼠标按下回调
    def mouse_button_callback(window, button, action, mods):
        nonlocal mouse_press, last_x, last_y
        if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
            mouse_press = True
            last_x, last_y = glfw.get_cursor_pos(window)
        elif action == glfw.RELEASE:
            mouse_press = False

    # 鼠标移动回调
    def cursor_pos_callback(window, x, y):
        nonlocal last_x, last_y
        if mouse_press:
            dx = x - last_x
            dy = y - last_y

            # 检查是否按下ALT键
            alt_pressed = (
                glfw.get_key(window, glfw.KEY_LEFT_ALT) == glfw.PRESS
                or glfw.get_key(window, glfw.KEY_RIGHT_ALT) == glfw.PRESS
            )

            # 左键+ALT拖动平移视角
            if alt_pressed:
                speed_factor = cam.distance * translate_speed
                cam.lookat[0] -= dx * speed_factor
                cam.lookat[1] += dy * speed_factor
                cam.lookat[0] = np.clip(cam.lookat[0], -5.0, 5.0)
                cam.lookat[1] = np.clip(cam.lookat[1], -5.0, 5.0)
            # 普通左键拖动旋转视角
            else:
                cam.azimuth += dx * rotate_speed
                cam.elevation += dy * rotate_speed
                cam.elevation = np.clip(cam.elevation, -90, 90)

            last_x, last_y = x, y

    # 鼠标滚轮回调（缩放）
    def scroll_callback(window, xoffset, yoffset):
        cam.distance *= (1 - yoffset * zoom_speed)
        cam.distance = np.clip(cam.distance, 0.5, 10.0)  # 限制距离范围

    # 键盘回调
    def key_callback(window, key, scancode, action, mods):
        if key == glfw.KEY_ESCAPE and action == glfw.PRESS:
            glfw.set_window_should_close(window, True)
        if key == glfw.KEY_R and action == glfw.PRESS:
            mujoco.mj_resetData(model, data)
            data.qpos[2] = 1.2
            data.qpos[7] = 0.3
            data.qpos[21] = -0.3
        # 切换标签显示的快捷键
        if key == glfw.KEY_L and action == glfw.PRESS:
            if opt.label != 0:
                opt.label = 0  # 关闭标签
            else:
                opt.label = 1  # 开启标签

    # 注册回调函数
    glfw.set_mouse_button_callback(window, mouse_button_callback)
    glfw.set_cursor_pos_callback(window, cursor_pos_callback)
    glfw.set_scroll_callback(window, scroll_callback)
    glfw.set_key_callback(window, key_callback)

    # 模拟循环
    while not glfw.window_should_close(window):
        mujoco.mj_step(model, data, nstep=5)

        # 渲染场景
        viewport = mujoco.MjrRect(0, 0, 1280, 720)
        mujoco.mjv_updateScene(model, data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
        mujoco.mjr_render(viewport, scene, context)

        glfw.swap_buffers(window)
        glfw.poll_events()

    glfw.terminate()

if __name__ == "__main__":
    xml_file = "../data/assets/humanoid.xml"
    main(xml_file)