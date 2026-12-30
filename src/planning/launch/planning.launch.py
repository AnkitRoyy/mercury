from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile
from nav2_common.launch import RewrittenYaml
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():

    pkg_planning = get_package_share_directory('planning')
    use_sim_time = LaunchConfiguration('use_sim_time')
    nav2_params_file = LaunchConfiguration('nav2_params_file')
    local_costmap_file = LaunchConfiguration('local_costmap_file')
    enable_cmd_safety = LaunchConfiguration('enable_cmd_safety')

    params = PathJoinSubstitution([
        os.path.join(pkg_planning, 'config'),
        nav2_params_file,
    ])
    global_costmap = os.path.join(pkg_planning, 'config', 'global_costmap.yaml')
    local_costmap = PathJoinSubstitution([
        os.path.join(pkg_planning, 'config'),
        local_costmap_file,
    ])
    nav_to_pose_bt_xml = os.path.join(
        pkg_planning, 'config', 'navigate_to_pose_no_recovery.xml'
    )
    nav_through_poses_bt_xml = os.path.join(
        pkg_planning, 'config', 'navigate_through_poses_no_recovery.xml'
    )
    configured_params = ParameterFile(
        RewrittenYaml(
            source_file=params,
            param_rewrites={'use_sim_time': use_sim_time},
            convert_types=True,
        ),
        allow_substs=True,
    )
    configured_global_costmap = ParameterFile(
        RewrittenYaml(
            source_file=global_costmap,
            param_rewrites={'use_sim_time': use_sim_time},
            convert_types=True,
        ),
        allow_substs=True,
    )
    configured_local_costmap = ParameterFile(
        RewrittenYaml(
            source_file=local_costmap,
            param_rewrites={'use_sim_time': use_sim_time},
            convert_types=True,
        ),
        allow_substs=True,
    )

    planner = Node(
        package='nav2_planner',
        executable='planner_server',
        name='planner_server',
        parameters=[configured_params, configured_global_costmap],
        output='screen'
    )

    controller = Node(
        condition=UnlessCondition(enable_cmd_safety),
        package='nav2_controller',
        executable='controller_server',
        name='controller_server',
        parameters=[configured_params, configured_local_costmap],
        output='screen'
    )

    controller_cmd_safe = Node(
        condition=IfCondition(enable_cmd_safety),
        package='nav2_controller',
        executable='controller_server',
        name='controller_server',
        parameters=[configured_params, configured_local_costmap],
        remappings=[('/cmd_vel', '/cmd_vel_raw')],
        output='screen'
    )

    bt_navigator = Node(
        package='nav2_bt_navigator',
        executable='bt_navigator',
        name='bt_navigator',
        # Override default Nav2 BT XMLs to disable all recovery behaviors
        # (no ClearEntireCostmap, Spin, Wait, or BackUp). Remove this dict
        # to re-enable Nav2's default recovery system.
        parameters=[
            configured_params,
            {
                'default_nav_to_pose_bt_xml': nav_to_pose_bt_xml,
                'default_nav_through_poses_bt_xml': nav_through_poses_bt_xml,
            },
        ],
        output='screen'
    )

    behavior = Node(
        package='nav2_behaviors',
        executable='behavior_server',
        name='behavior_server',
        parameters=[configured_params],
        output='screen'
    )

    lifecycle_manager = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_navigation',
        parameters=[{
            'use_sim_time': use_sim_time,
            'autostart': True,
            'node_names': [
                'planner_server',
                'controller_server',
                'bt_navigator',
                'behavior_server'
            ]
        }]
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            description='Use simulation (Gazebo) clock if true'
        ),
        DeclareLaunchArgument(
            'nav2_params_file',
            default_value='nav2_params.yaml',
            description='Nav2 parameters filename inside planning/config'
        ),
        DeclareLaunchArgument(
            'local_costmap_file',
            default_value='local_costmap.yaml',
            description='Local costmap parameters filename inside planning/config'
        ),
        DeclareLaunchArgument(
            'enable_cmd_safety',
            default_value='false',
            description='Remap controller_server /cmd_vel -> /cmd_vel_raw for cmd_safety_node'
        ),
        planner,
        controller,
        controller_cmd_safe,
        bt_navigator,
        behavior,
        lifecycle_manager
    ])
