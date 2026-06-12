# SLAM-Simulation-Data-Processing
本repo是我的毕设代码留档，仅供参考学习（主要是怕自己忘了）

## 1.概述
### 1.1 我们需要用到的项目

1. [ROS2-SLAM-Simulation](https://github.com/YukkimuraHinata/ROS2-SLAM-Simulation)

    本项目基于Ubuntu 22.04 + ROS2 Humble，使用方法见项目里的教程

2. [apriltag_docking](https://github.com/YukkimuraHinata/apriltag_docking)

    需要注意的是，这个项目基于Ubuntu 20.04 + ROS2 Foxy，这个版本已经EOL

3. [Astryin](https://github.com/kehan-zhou/astryin)

    使用Astryin，我们可以对得到的数据进行分析

    例如，总结性的信息

    <img src="./others/pics/astryin.png" alt="总结信息" width="70%" height="70%">

### 1.2 其它可参考的项目
1. [KDBot](https://github.com/MDJSJ/ros2_slam)

    这是一个完整的ROS2学习项目，包含两轮差速底盘机器人、多种传感器和SLAM功能的Gazebo仿真

    还有详细的仿真步骤讲解，关键概念的介绍，唯一的不足就是在我的电脑上跑不起来

2. [yahboom_rosmaster](https://github.com/automaticaddison/yahboom_rosmaster)

    本项目基于Ubuntu 24.04 + ROS2 Jazzy，是一个麦轮小车，SLAM + AprilTag

    它有丰富的[学习资料](https://automaticaddison.com/autonomous-docking-with-apriltags-using-nav2-ros-2-jazzy/)，简易教程见[rosmaster-x3-gazebo-jazzy](https://github.com/aryan-py/rosmaster-x3-gazebo-jazzy)

    如果你想完全掌握ROS2，那么这个项目不可错过

    如果你在虚拟机里（笔者使用VMware 25H2）使用本项目，则可能遇到gz sim画面闪烁的问题，此时，首先排查是否已安装`open-vm-tools`，随后，在虚拟机设置里勾选`加速3D图形`。随后，尝试

    ```bash
    gz sim --render-engine ogre
    ```
    如果渲染正常，那么编辑`~/.gz/sim/8/gui.config`或`/usr/share/gz/gz-sim8/config`文件，

    在文件中找到`<engine>ogre2</engine>`，将其中的`ogre2`改为`ogre`

3. [Webots ROS2 Spot](https://github.com/MASKOR/webots_ros2_spot)

    使用Webots仿真波士顿动力的机器人

## 2.进行数据分析
### 2.1 开始收集数据

我们使用`ros2 bag`工具收集数据，具体教程在SLAM Simulation项目中。

### 2.2 对数据进行分析
1. 首先当然是安装Python，笔者使用的是Python 3.14

2. 使用`analyze_nav_error.py`分析激光SLAM的数据

3. 使用`analyze_tag_nav.py`分析AprilTag的数据

4. 使用`measured_value_analysis/analyze_measured_value.py`分析实车测试的数据，并进行独立T检验

    示例数据存放在`measured_value.csv`中

5. 使用`Astryin`分析速度图和轨迹图

    由于数据缺失，Astryin只对激光SLAM导航的数据有较好的结果

<div style="display: flex; gap: 10px; align-items: center;">
  <img src="./others/pics/velocity.png" alt="速度图" height="200">
  <img src="./others/pics/traje.png" alt="轨迹图" height="300">
</div>

## 3.其它

`AprilTag/apriltag_official_demo.py`展示了AprilTag的识别流程

其它东西统一放在`others`文件夹内