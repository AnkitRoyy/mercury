from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():

    use_slam_arg = DeclareLaunchArgument(
        'use_slam',
        default_value='false',
        description='Run slam_toolbox for map->odom TF instead of static identity transform'
    )
    use_slam = LaunchConfiguration('use_slam')

    ekf = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('localization'),
                'launch',
                'ekf.launch.py'
            ])
        )
    )

    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('localization'),
                'launch',
                'slam.launch.py'
            ])
        ),
        condition=IfCondition(use_slam)
    )

    fixed_map_to_odom = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='fixed_map_to_odom',
        arguments=['--frame-id', 'map', '--child-frame-id', 'odom'],
        parameters=[{'use_sim_time': True}],
        condition=UnlessCondition(use_slam),
        output='screen'
    )

    lifecycle_manager = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_localization',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'autostart': True,
            'bond_timeout': 10.0,
            'node_names': ['slam_toolbox']
        }]
    )

    # --- GPS localization pipeline ---
    pkg_loc = get_package_share_directory('localization')
    navsat_params = os.path.join(pkg_loc, 'config', 'navsat_transform.yaml')

    navsat_transform = Node(
        package='robot_localization',
        executable='navsat_transform_node',
        name='navsat_transform_node',
        output='screen',
        parameters=[navsat_params],
        remappings=[
            ('gps/fix', '/gps_fixed'),
            ('imu', '/imu'),
            ('odometry/filtered', '/odometry/filtered'),
        ]
    )

    gps_relay = Node(
        package='simulation',
        executable='gps_relay',
        name='gps_relay',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    return LaunchDescription([
        use_slam_arg,
        ekf,
        slam,
        fixed_map_to_odom,
        # lifecycle_manager,
        navsat_transform,
        gps_relay,
    ])