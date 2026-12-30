from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction, SetEnvironmentVariable
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from ament_index_python.packages import get_package_share_directory
import os
import xacro

def generate_launch_description():

    pkg_desc = get_package_share_directory('description')
    xacro_file = os.path.join(pkg_desc, 'urdf', 'robot.urdf.xacro')
    
    pkg_sim = get_package_share_directory('simulation')

    world_file = os.path.join(
        pkg_sim,
        'worlds',
        'mercury.sdf'
    )
    images_dir = os.path.join(pkg_sim, 'models', 'images')

    import re
    with open(world_file, 'r') as f:
        world_content = f.read()

    for i in range(1, 7):
        world_content = world_content.replace(
            f'photo{i}.jpg',
            f'file://{images_dir}/photo{i}.jpg'
        )

    import tempfile
    tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.sdf', delete=False)
    tmp.write(world_content)
    tmp.flush()
    world_file = tmp.name

    headless = LaunchConfiguration('headless')
    enable_turret_camera = LaunchConfiguration('enable_turret_camera')
    enable_fault_injector = LaunchConfiguration('enable_fault_injector')

    return LaunchDescription([

        DeclareLaunchArgument(
            'headless',
            default_value='false',
            description='Run Gazebo Harmonic in headless rendering mode'
        ),

        DeclareLaunchArgument(
            'enable_turret_camera',
            default_value='true',
            description='Bridge /turret_camera/image_raw when turret camera sensor is enabled'
        ),

        DeclareLaunchArgument(
            'enable_fault_injector',
            default_value='false',
            description='Remap camera bridge to /camera/image_raw_sim for lane_fault_node'
        ),

        SetEnvironmentVariable('GZ_IP', '127.0.0.1'),

        SetEnvironmentVariable(
            'GZ_SIM_RESOURCE_PATH',
            os.path.join(pkg_sim, 'models') + ':' + os.path.join(pkg_sim, 'models', 'images'),

        ),
        ExecuteProcess(
            cmd=['gz', 'sim', '-r', world_file],
            condition=UnlessCondition(headless),
            output='screen'
        ),
        ExecuteProcess(
            cmd=['gz', 'sim', '-r', '-s', '--headless-rendering', world_file],
            condition=IfCondition(headless),
            output='screen'
        ),

        Node(
            package='ros_gz_sim',
            executable='create',
            arguments=[
                '-topic', 'robot_description',
                # '-x', '20.0',
                # '-y', '-38.0',
                # '-Y', '-3.14',
            ],
            parameters=[{'use_sim_time': True}],    
            output='screen'
        ),

        TimerAction(
            period=5.0,
            actions=[
                Node(
                    package='controller_manager',
                    executable='spawner',
                    arguments=['joint_state_broadcaster'],
                    parameters=[{'use_sim_time': True}],
                    output='screen'
                ),
                Node(
                    package='controller_manager',
                    executable='spawner',
                    arguments=[
                        'diff_drive_controller',
                    ],
                    parameters=[{'use_sim_time': True}],
                    output='screen'
                ),
                Node(
                    package='controller_manager',
                    executable='spawner',
                    arguments=['turret_controller'],
                    parameters=[{'use_sim_time': True}],
                    output='screen'
                ),
            ]
        ),
        
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            arguments=[
                '/ground_truth/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
                '/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
                '/gps@sensor_msgs/msg/NavSatFix[gz.msgs.NavSat',
                '/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
                '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            ],
            parameters=[{'use_sim_time': True}],
            remappings=[('/clock', '/clock_raw')],
            output='screen'
        ),

        Node(
            package='lane_memory',
            executable='clock_throttle',
            name='clock_throttle',
            parameters=[{'rate_hz': 50.0}],
            output='screen'
        ),

        Node(
            condition=UnlessCondition(enable_fault_injector),
            package='ros_gz_bridge',
            executable='parameter_bridge',
            arguments=[
                '/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
            ],
            parameters=[{'use_sim_time': True}],
            output='screen'
        ),

        Node(
            condition=IfCondition(enable_fault_injector),
            package='ros_gz_bridge',
            executable='parameter_bridge',
            arguments=[
                '/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
            ],
            parameters=[{'use_sim_time': True}],
            remappings=[('/camera/image_raw', '/camera/image_raw_sim')],
            output='screen'
        ),

        Node(
            condition=IfCondition(enable_turret_camera),
            package='ros_gz_bridge',
            executable='parameter_bridge',
            arguments=[
                '/turret_camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
            ],
            parameters=[{'use_sim_time': True}],
            output='screen'
        ),

        Node(
            package='bringup',
            executable='twist_to_stamped',
            name='twist_to_stamped',
            parameters=[{'use_sim_time': True}],
            remappings=[('/cmd_vel_stamped', '/diff_drive_controller/cmd_vel')],
            output='screen'
        ),
    ])