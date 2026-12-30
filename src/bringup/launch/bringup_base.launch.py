from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():

    declare_xacro_file_arg = DeclareLaunchArgument(
        'xacro_file',
        description='Path to the xacro file'
    )

    declare_use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time',
        default_value='false',
        description='Use simulation (Gazebo) clock if true'
    )

    declare_localization_launch_arg = DeclareLaunchArgument(
        'localization_launch',
        default_value='localization.launch.py',
        description='Localization launch file to include'
    )

    declare_camera_hfov_arg = DeclareLaunchArgument(
        'camera_hfov',
        default_value='1.047',
        description='Camera horizontal FOV in radians'
    )

    declare_use_carrot_arg = DeclareLaunchArgument(
        'use_carrot',
        default_value='true',
        description='Enable intermediate lane carrot publishing (false = forward /final_goal once to Nav2)'
    )

    declare_nav2_params_file_arg = DeclareLaunchArgument(
        'nav2_params_file',
        default_value='nav2_params.yaml',
        description='Nav2 parameters filename inside planning/config'
    )

    declare_local_costmap_file_arg = DeclareLaunchArgument(
        'local_costmap_file',
        default_value='local_costmap.yaml',
        description='Local costmap parameters filename inside planning/config'
    )

    declare_xacro_args_arg = DeclareLaunchArgument(
        'xacro_args',
        default_value='',
        description='Optional space-separated xacro arguments'
    )

    declare_use_rviz_arg = DeclareLaunchArgument(
        'use_rviz',
        default_value='true',
        description='Launch RViz2 if true'
    )

    declare_show_carrot_window_arg = DeclareLaunchArgument(
        'show_carrot_window',
        default_value='true',
        description='Show lane_bev_carrot debug/window GUI if true'
    )

    declare_use_oriented_footprint_clear_arg = DeclareLaunchArgument(
        'use_oriented_footprint_clear',
        default_value='false',
        description='Clear lane costmap using oriented robot footprint instead of circular radius'
    )

    declare_wall_extend_min_m_arg = DeclareLaunchArgument(
        'wall_extend_min_m',
        default_value='0.80',
        description='Minimum forward distance (m) to extend lane walls toward the robot'
    )

    declare_enable_local_costmap_arg = DeclareLaunchArgument(
        'enable_local_costmap',
        default_value='false',
        description='Publish 10 Hz local odom lane costmap on /perception/lane_costmap_local'
    )

    declare_enable_lane_memory_arg = DeclareLaunchArgument(
        'enable_lane_memory',
        default_value='false',
        description='Enable lane_memory segment node (lane_costmap publishes observations only)'
    )

    declare_memory_policy_arg = DeclareLaunchArgument(
        'memory_policy',
        default_value='fixed',
        description='Lane memory retention policy'
    )

    declare_max_segments_arg = DeclareLaunchArgument(
        'max_segments', default_value='30',
        description='Shared segment capacity K_max'
    )
    declare_enable_keep_nearby_arg = DeclareLaunchArgument(
        'enable_keep_nearby', default_value='true',
        description='Keep nearby segments under K_max'
    )
    declare_enable_clear_view_delete_arg = DeclareLaunchArgument(
        'enable_clear_view_delete', default_value='true',
        description='Delete unseen segments in clear view'
    )
    declare_enable_unseen_slowdown_arg = DeclareLaunchArgument(
        'enable_unseen_slowdown', default_value='true',
        description='Slow down via /speed_limit (>= 20%) when blind'
    )
    declare_enable_cmd_safety_arg = DeclareLaunchArgument(
        'enable_cmd_safety', default_value='false',
        description='Enable post-MPPI cmd_safety_node'
    )
    declare_enable_final_cmd_check_arg = DeclareLaunchArgument(
        'enable_final_cmd_check', default_value='true',
        description='Enable final P_cross command filter in cmd_safety_node'
    )
    declare_enable_fault_injector_arg = DeclareLaunchArgument(
        'enable_fault_injector', default_value='false',
        description='Enable fault injector proxy for evaluation'
    )
    declare_fault_scenario_arg = DeclareLaunchArgument('fault_scenario', default_value='T1')
    declare_fault_seed_arg = DeclareLaunchArgument('fault_seed', default_value='0')
    declare_rviz_config_arg = DeclareLaunchArgument(
        'rviz_config',
        default_value='bringup.rviz',
        description='RViz config filename inside bringup/config/'
    )

    use_sim_time = LaunchConfiguration('use_sim_time')
    localization_launch = LaunchConfiguration('localization_launch')
    camera_hfov = LaunchConfiguration('camera_hfov')

    description = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('description'),
                'launch',
                'description.launch.py'
            ])
        ),
        launch_arguments={
            'xacro_file':    LaunchConfiguration('xacro_file'),
            'xacro_args':    LaunchConfiguration('xacro_args'),
            'use_sim_time':  use_sim_time,
        }.items()
    )

    localization = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('localization'),
                'launch',
                localization_launch
            ])
        ),
        launch_arguments={'use_sim_time': use_sim_time}.items()
    )

    planning = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('planning'),
                'launch',
                'planning.launch.py'
            ])
        ),
        launch_arguments={
            'use_sim_time': use_sim_time,
            'nav2_params_file': LaunchConfiguration('nav2_params_file'),
            'local_costmap_file': LaunchConfiguration('local_costmap_file'),
            'enable_cmd_safety': LaunchConfiguration('enable_cmd_safety'),
        }.items()
    )

    perception = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('perception'),
                'launch',
                'perception.launch.py'
            ])
        ),
        launch_arguments={
            'use_sim_time':                 use_sim_time,
            'camera_hfov':                  camera_hfov,
            'use_oriented_footprint_clear': LaunchConfiguration('use_oriented_footprint_clear'),
            'wall_extend_min_m':            LaunchConfiguration('wall_extend_min_m'),
            'enable_local_costmap':         LaunchConfiguration('enable_local_costmap'),
            'enable_lane_memory':           LaunchConfiguration('enable_lane_memory'),
            'memory_policy':                LaunchConfiguration('memory_policy'),
            'max_segments':                 LaunchConfiguration('max_segments'),
            'enable_keep_nearby':           LaunchConfiguration('enable_keep_nearby'),
            'enable_clear_view_delete':     LaunchConfiguration('enable_clear_view_delete'),
            'enable_unseen_slowdown':       LaunchConfiguration('enable_unseen_slowdown'),
            'enable_cmd_safety':            LaunchConfiguration('enable_cmd_safety'),
            'enable_final_cmd_check':       LaunchConfiguration('enable_final_cmd_check'),
            'enable_fault_injector':        LaunchConfiguration('enable_fault_injector'),
            'fault_scenario':               LaunchConfiguration('fault_scenario'),
            'fault_seed':                   LaunchConfiguration('fault_seed'),
        }.items()
    )

    lane_bev_carrot_node = Node(
        package='perception',
        executable='lane_bev_carrot',
        name='lane_bev_carrot',
        output='screen',
        parameters=[{
            'use_sim_time':          use_sim_time,
            'use_carrot':            ParameterValue(LaunchConfiguration('use_carrot'), value_type=bool),
            'carrot_dist_m':         2.5,
            'goal_tolerance':        1.0,
            'publish_rate':          8.0,
            'allow_standalone_nn':   False,
            'mask_stale_sec':        1.5,
            'camera_hfov':           ParameterValue(camera_hfov, value_type=float),
            'image_width':           640,
            'image_height':          480,
            'min_proj_m':            0.3,
            'max_proj_m':            6.0,
            'max_carrot_dist_m':     4.5,
            'safe_cost_max':         50,
            'min_clear_m':           0.85,
            'obstacle_min_range':    0.50,
            'safety_radius':         0.50,
            'show_window':           ParameterValue(LaunchConfiguration('show_carrot_window'), value_type=bool),
            'show_debug':            ParameterValue(LaunchConfiguration('show_carrot_window'), value_type=bool),
            'publish_without_goal':  False,
        }]
    )

    rviz_node = Node(
        condition=IfCondition(LaunchConfiguration('use_rviz')),
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        parameters=[{'use_sim_time': use_sim_time}],
        arguments=['-d', PathJoinSubstitution([
            FindPackageShare('bringup'),
            'config',
            LaunchConfiguration('rviz_config')
        ])],
        output='screen'
    )

    return LaunchDescription([
        declare_xacro_file_arg,
        declare_use_sim_time_arg,
        declare_localization_launch_arg,
        declare_camera_hfov_arg,
        declare_use_carrot_arg,
        declare_nav2_params_file_arg,
        declare_local_costmap_file_arg,
        declare_xacro_args_arg,
        declare_use_rviz_arg,
        declare_show_carrot_window_arg,
        declare_use_oriented_footprint_clear_arg,
        declare_wall_extend_min_m_arg,
        declare_enable_local_costmap_arg,
        declare_enable_lane_memory_arg,
        declare_memory_policy_arg,
        declare_max_segments_arg,
        declare_enable_keep_nearby_arg,
        declare_enable_clear_view_delete_arg,
        declare_enable_unseen_slowdown_arg,
        declare_enable_cmd_safety_arg,
        declare_enable_final_cmd_check_arg,
        declare_enable_fault_injector_arg,
        declare_fault_scenario_arg,
        declare_fault_seed_arg,
        declare_rviz_config_arg,
        description,
        localization,
        planning,
        perception,
        lane_bev_carrot_node,
        rviz_node,
    ])
