from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    pkg_desc = get_package_share_directory('description')
    xacro_file = os.path.join(pkg_desc, 'urdf', 'robot_real.urdf.xacro')

    swap_motors_arg = DeclareLaunchArgument(
        'swap_motors',
        default_value='false',
        description='Swap left and right motor channels if physically wired inverted'
    )
    swap_motors = LaunchConfiguration('swap_motors')

    video_path_arg = DeclareLaunchArgument(
        'video_path',
        default_value='',
        description='Optional path to a recorded video file to feed /camera/image_raw instead of usb_cam'
    )
    video_path = LaunchConfiguration('video_path')

    video_loop_arg = DeclareLaunchArgument(
        'video_loop',
        default_value='true',
        description='Loop video playback when using video_path'
    )
    video_loop = LaunchConfiguration('video_loop')

    video_fps_arg = DeclareLaunchArgument(
        'video_fps',
        default_value='0.0',
        description='Override video playback FPS when using video_path (0.0 = source FPS)'
    )
    video_fps = LaunchConfiguration('video_fps')

    show_telemetry_arg = DeclareLaunchArgument(
        'show_telemetry',
        default_value='true',
        description='Launch the separate Mercury UGV Live Telemetry GUI window'
    )
    show_telemetry = LaunchConfiguration('show_telemetry')

    camera_hfov_arg = DeclareLaunchArgument(
        'camera_hfov',
        default_value='1.688',
        description='Real lane camera horizontal FOV in radians (~96.7 deg for Angetube)'
    )
    camera_hfov = LaunchConfiguration('camera_hfov')
    
    hardware = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('hardware'),
                'launch',
                'hardware.launch.py'
            ])
        ),
        launch_arguments={
            'swap_motors': swap_motors,
            'video_path':  video_path,
            'video_loop':  video_loop,
            'video_fps':   video_fps,
        }.items()
    )

    base = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(             
            PathJoinSubstitution([
                FindPackageShare('bringup'),
                'launch',
                'bringup_base.launch.py'
            ])
        ),
        launch_arguments={
            'xacro_file': xacro_file,
            'use_sim_time': 'false',
            'localization_launch': 'real_localization.launch.py',
            'camera_hfov': camera_hfov,
        }.items()
    )

    telemetry_node = Node(
        condition=IfCondition(show_telemetry),
        package='watchdog_monitor',
        executable='telemetry_window',
        name='telemetry_window',
        output='screen',
    )

    return LaunchDescription([
        swap_motors_arg,
        video_path_arg,
        video_loop_arg,
        video_fps_arg,
        show_telemetry_arg,
        camera_hfov_arg,
        hardware,
        base,
        telemetry_node,
    ])
