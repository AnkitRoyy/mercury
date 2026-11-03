from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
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
    
    hardware = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('hardware'),
                'launch',
                'hardware.launch.py'
            ])
        ),
        launch_arguments={'swap_motors': swap_motors}.items()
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
        }.items()
    )

    return LaunchDescription([
        swap_motors_arg,
        hardware,
        base
    ])
