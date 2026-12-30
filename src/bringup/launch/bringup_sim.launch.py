from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, PythonExpression
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    pkg_desc = get_package_share_directory('description')
    xacro_file = os.path.join(pkg_desc, 'urdf', 'robot.urdf.xacro')

    declare_headless_arg = DeclareLaunchArgument(
        'headless',
        default_value='false',
        description='Run Gazebo simulation headless if true'
    )

    declare_use_rviz_arg = DeclareLaunchArgument(
        'use_rviz',
        default_value='true',
        description='Launch RViz2 if true (forced false when headless:=true)'
    )

    declare_show_carrot_window_arg = DeclareLaunchArgument(
        'show_carrot_window',
        default_value='true',
        description='Show lane_bev_carrot debug window if true (forced false when headless:=true)'
    )

    declare_enable_turret_camera_arg = DeclareLaunchArgument(
        'enable_turret_camera',
        default_value='false',
        description='Enable turret camera Gazebo sensor and bridge'
    )

    declare_memory_policy_arg = DeclareLaunchArgument(
        'memory_policy',
        default_value='prob_kl_future',
        description='Lane memory retention policy for simulation'
    )
    declare_max_segments_arg = DeclareLaunchArgument('max_segments', default_value='30')
    declare_enable_keep_nearby_arg = DeclareLaunchArgument('enable_keep_nearby', default_value='true')
    declare_enable_clear_view_delete_arg = DeclareLaunchArgument('enable_clear_view_delete', default_value='true')
    declare_enable_unseen_slowdown_arg = DeclareLaunchArgument('enable_unseen_slowdown', default_value='true')
    declare_enable_final_cmd_check_arg = DeclareLaunchArgument('enable_final_cmd_check', default_value='true')
    declare_enable_fault_injector_arg = DeclareLaunchArgument('enable_fault_injector', default_value='false')
    declare_fault_scenario_arg = DeclareLaunchArgument('fault_scenario', default_value='T1')
    declare_fault_seed_arg = DeclareLaunchArgument('fault_seed', default_value='0')
    declare_rviz_config_arg = DeclareLaunchArgument('rviz_config', default_value='bringup.rviz')

    use_rviz = PythonExpression([
        "'false' if '", LaunchConfiguration('headless'), "'.lower() == 'true' else '",
        LaunchConfiguration('use_rviz'), "'"
    ])

    show_carrot_window = PythonExpression([
        "'false' if '", LaunchConfiguration('headless'), "'.lower() == 'true' else '",
        LaunchConfiguration('show_carrot_window'), "'"
    ])

    simulation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('simulation'),
                'launch',
                'simulation.launch.py'
            ])
        ),
        launch_arguments={
            'headless': LaunchConfiguration('headless'),
            'enable_turret_camera': LaunchConfiguration('enable_turret_camera'),
            'enable_fault_injector': LaunchConfiguration('enable_fault_injector'),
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
            'xacro_args': ['enable_turret_camera:=', LaunchConfiguration('enable_turret_camera')],
            'use_sim_time': 'true',
            'localization_launch': 'localization.launch.py',
            'camera_hfov': '1.688',
            'nav2_params_file': 'nav2_params_sim.yaml',
            'local_costmap_file': 'local_costmap_sim.yaml',
            'use_rviz': use_rviz,
            'show_carrot_window': show_carrot_window,
            'use_oriented_footprint_clear': 'true',
            'wall_extend_min_m': '0.35',
            'enable_local_costmap': 'true',
            'enable_lane_memory': 'true',
            'memory_policy': LaunchConfiguration('memory_policy'),
            'max_segments': LaunchConfiguration('max_segments'),
            'enable_keep_nearby': LaunchConfiguration('enable_keep_nearby'),
            'enable_clear_view_delete': LaunchConfiguration('enable_clear_view_delete'),
            'enable_unseen_slowdown': LaunchConfiguration('enable_unseen_slowdown'),
            'enable_cmd_safety': 'true',
            'enable_final_cmd_check': LaunchConfiguration('enable_final_cmd_check'),
            'enable_fault_injector': LaunchConfiguration('enable_fault_injector'),
            'fault_scenario': LaunchConfiguration('fault_scenario'),
            'fault_seed': LaunchConfiguration('fault_seed'),
            'rviz_config': LaunchConfiguration('rviz_config'),
        }.items()
    )
    
    return LaunchDescription([
        declare_headless_arg,
        declare_use_rviz_arg,
        declare_show_carrot_window_arg,
        declare_enable_turret_camera_arg,
        declare_memory_policy_arg,
        declare_max_segments_arg,
        declare_enable_keep_nearby_arg,
        declare_enable_clear_view_delete_arg,
        declare_enable_unseen_slowdown_arg,
        declare_enable_final_cmd_check_arg,
        declare_enable_fault_injector_arg,
        declare_fault_scenario_arg,
        declare_fault_seed_arg,
        declare_rviz_config_arg,
        simulation,
        base
    ])
