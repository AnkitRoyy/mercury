from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():

    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time', default_value='true'
    )
    enable_lane_detection_arg = DeclareLaunchArgument(
        'enable_lane_detection', default_value='false',
        description='Optional legacy /lane_center_error node (disabled by default to save CPU)'
    )
    camera_hfov_arg = DeclareLaunchArgument(
        'camera_hfov', default_value='1.047',
        description='Camera horizontal FOV in radians'
    )
    use_oriented_footprint_clear_arg = DeclareLaunchArgument(
        'use_oriented_footprint_clear', default_value='false',
        description='Use asymmetric oriented body footprint clearing instead of 0.80m circle'
    )
    wall_extend_min_m_arg = DeclareLaunchArgument(
        'wall_extend_min_m', default_value='0.80',
        description='Minimum distance (m) for extending visible lane walls back toward robot'
    )
    enable_local_costmap_arg = DeclareLaunchArgument(
        'enable_local_costmap', default_value='false',
        description='Enable 10 Hz rolling 12x12m odom lane costmap (/perception/lane_costmap_local)'
    )
    enable_lane_memory_arg = DeclareLaunchArgument(
        'enable_lane_memory', default_value='false',
        description='Enable Phase 2 lane_memory node (lane_costmap publishes observations only)'
    )
    memory_policy_arg = DeclareLaunchArgument(
        'memory_policy', default_value='fixed',
        description='Lane memory retention policy (fixed, fixed_long, path_distance, prob_no_influence, prob_kl_now, prob_kl_future)'
    )
    max_segments_arg = DeclareLaunchArgument(
        'max_segments', default_value='30',
        description='Shared segment memory capacity budget K_max'
    )
    enable_keep_nearby_arg = DeclareLaunchArgument(
        'enable_keep_nearby', default_value='true',
        description='Never evict high-confidence segments within keep_nearby_dist_m under K_max'
    )
    enable_clear_view_delete_arg = DeclareLaunchArgument(
        'enable_clear_view_delete', default_value='true',
        description='Apply negative log-odds when clear road visibility sees no paint'
    )
    enable_unseen_slowdown_arg = DeclareLaunchArgument(
        'enable_unseen_slowdown', default_value='true',
        description='Reduce /speed_limit (>= 20%) and stop if blind past max_blind_stop_dist_m'
    )
    enable_cmd_safety_arg = DeclareLaunchArgument(
        'enable_cmd_safety', default_value='false',
        description='Launch cmd_safety_node bridging /cmd_vel_raw -> /cmd_vel'
    )
    enable_final_cmd_check_arg = DeclareLaunchArgument(
        'enable_final_cmd_check', default_value='true',
        description='Enable post-MPPI P_cross safety check inside cmd_safety_node'
    )
    enable_fault_injector_arg = DeclareLaunchArgument(
        'enable_fault_injector', default_value='false',
        description='Enable Phase 5 lane_fault_node proxy'
    )
    fault_scenario_arg = DeclareLaunchArgument(
        'fault_scenario', default_value='T1',
        description='Fault scenario T1..T10'
    )
    fault_seed_arg = DeclareLaunchArgument(
        'fault_seed', default_value='0',
        description='Fault injector RNG seed'
    )
    use_sim_time = LaunchConfiguration('use_sim_time')
    enable_lane_detection = LaunchConfiguration('enable_lane_detection')
    camera_hfov = LaunchConfiguration('camera_hfov')
    use_oriented_footprint_clear = LaunchConfiguration('use_oriented_footprint_clear')
    wall_extend_min_m = LaunchConfiguration('wall_extend_min_m')
    enable_local_costmap = LaunchConfiguration('enable_local_costmap')
    enable_lane_memory = LaunchConfiguration('enable_lane_memory')
    memory_policy = LaunchConfiguration('memory_policy')
    max_segments = LaunchConfiguration('max_segments')
    enable_keep_nearby = LaunchConfiguration('enable_keep_nearby')
    enable_clear_view_delete = LaunchConfiguration('enable_clear_view_delete')
    enable_unseen_slowdown = LaunchConfiguration('enable_unseen_slowdown')
    enable_cmd_safety = LaunchConfiguration('enable_cmd_safety')
    enable_final_cmd_check = LaunchConfiguration('enable_final_cmd_check')
    enable_fault_injector = LaunchConfiguration('enable_fault_injector')
    fault_scenario = LaunchConfiguration('fault_scenario')
    fault_seed = LaunchConfiguration('fault_seed')

    lane_detection_node = Node(
        condition=IfCondition(enable_lane_detection),
        package='perception',
        executable='lane_detection',
        name='lane_detection_node',
        output='screen',
        parameters=[{
            'use_sim_time':       use_sim_time,
            'image_topic':        '/camera/image_raw',
            'show_debug':         False,
            'show_window':        False,

            'roi_top_frac':       0.35,

            'white_v_min':        170,
            'white_s_max':        60,

            'close_kw':           5,
            'close_kh':           25,

            'hough_threshold':    15,
            'hough_min_len':      20.0,
            'hough_max_gap':      40.0,

            'canny_low':          30.0,
            'canny_high':         100.0,

            'min_slope_abs':      0.2,
            'max_slope_abs':      4.0,
            'lane_half_width_px': 160.0,
            'min_lane_sep_px':    120.0,
            'ema_alpha':          0.30,
        }]
    )

    lane_costmap_params = [{
        'use_sim_time':   use_sim_time,
        'map_width_m':    150.0,
        'map_height_m':   150.0,
        'resolution':      0.10,
        'map_origin_x':  -75.0,
        'map_origin_y':  -75.0,
        'camera_hfov':   ParameterValue(camera_hfov, value_type=float),
        'image_width':   640,
        'image_height':  480,
        'roi_top_frac':  0.35,
        'white_v_min':   170,
        'white_s_max':   60,
        'sample_rows':   30,
        'blob_min_aspect':  2.5,
        'blob_min_area':    60,
        'hough_min_len':    20.0,
        'hough_max_gap':    40.0,
        'hough_threshold':  15,
        'min_span_frac':    0.03,
        'lethal_band_px':   20,
        'obstacle_pixels_outside': 48,
        'free_pixels_inside':      32,
        'publish_rate':     2.0,
        'process_every_n':  2,
        'blob_max_circularity': 0.35,
        'use_oriented_footprint_clear': ParameterValue(use_oriented_footprint_clear, value_type=bool),
        'wall_extend_min_m':            ParameterValue(wall_extend_min_m, value_type=float),
        'enable_local_costmap':         ParameterValue(enable_local_costmap, value_type=bool),
        'enable_lane_memory':           ParameterValue(enable_lane_memory, value_type=bool),
    }]

    lane_costmap = Node(
        condition=UnlessCondition(enable_fault_injector),
        package='perception',
        executable='lane_costmap',
        name='lane_costmap',
        output='screen',
        parameters=lane_costmap_params,
    )

    lane_costmap_fault = Node(
        condition=IfCondition(enable_fault_injector),
        package='perception',
        executable='lane_costmap',
        name='lane_costmap',
        output='screen',
        parameters=lane_costmap_params,
        remappings=[
            ('/perception/lane_observations', '/perception/lane_observations_raw'),
            ('/perception/visibility_mask', '/perception/visibility_mask_raw'),
        ],
    )

    lane_fault_node = Node(
        condition=IfCondition(enable_fault_injector),
        package='simulation',
        executable='lane_fault_node',
        name='lane_fault_node',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'scenario':     fault_scenario,
            'seed':         ParameterValue(fault_seed, value_type=int),
        }],
    )

    lane_memory_node = Node(
        condition=IfCondition(enable_lane_memory),
        package='lane_memory',
        executable='lane_memory_node',
        name='lane_memory',
        output='screen',
        parameters=[{
            'use_sim_time':                 use_sim_time,
            'memory_policy':                memory_policy,
            'max_segments':                 ParameterValue(max_segments, value_type=int),
            'enable_keep_nearby':           ParameterValue(enable_keep_nearby, value_type=bool),
            'enable_clear_view_delete':     ParameterValue(enable_clear_view_delete, value_type=bool),
            'enable_unseen_slowdown':       ParameterValue(enable_unseen_slowdown, value_type=bool),
            'use_oriented_footprint_clear': ParameterValue(use_oriented_footprint_clear, value_type=bool),
            'map_width_m':                  150.0,
            'map_height_m':                 150.0,
            'resolution':                   0.10,
            'map_origin_x':                 -75.0,
            'map_origin_y':                 -75.0,
            'global_publish_rate':          1.0,
            'local_map_size_m':             12.0,
            'local_resolution':             0.05,
            'local_publish_rate':           10.0,
        }]
    )

    cmd_safety_node = Node(
        condition=IfCondition(enable_cmd_safety),
        package='lane_memory',
        executable='cmd_safety_node',
        name='cmd_safety',
        output='screen',
        parameters=[{
            'use_sim_time':           use_sim_time,
            'enable_final_cmd_check': ParameterValue(enable_final_cmd_check, value_type=bool),
        }]
    )

    pothole_costmap = Node(
        package='perception',
        executable='pothole_costmap',
        name='pothole_costmap',
        output='screen',
        parameters=[{
            'use_sim_time':          use_sim_time,
            'map_width_m':           150.0,
            'map_height_m':          150.0,
            'resolution':             0.10,
            'map_origin_x':         -75.0,
            'map_origin_y':         -75.0,
            # Camera
            'camera_hfov':           ParameterValue(camera_hfov, value_type=float),
            'image_width':           640,
            'image_height':          480,
            'roi_top_frac':          0.35,
            # Detection thresholds
            'white_v_min':           130,
            'white_s_max':            80,
            'blob_min_area':         400,
            'blob_min_circularity':  0.40,
            'blob_max_aspect':       2.8,
            # World-space pothole size
            'min_pothole_r':         0.20,
            'max_pothole_r':         1.0,
            'inflation_pad':         0.1,
            'radius_samples':        12,
            # Performance
            'publish_rate':          2.0,
            'process_every_n':       5,
            # Projection safety
            'max_proj_m':            4.99,
            'min_proj_m':            0.3,
            'forward_only':          True,
        }]
    )

    return LaunchDescription([
        use_sim_time_arg,
        enable_lane_detection_arg,
        camera_hfov_arg,
        use_oriented_footprint_clear_arg,
        wall_extend_min_m_arg,
        enable_local_costmap_arg,
        enable_lane_memory_arg,
        memory_policy_arg,
        max_segments_arg,
        enable_keep_nearby_arg,
        enable_clear_view_delete_arg,
        enable_unseen_slowdown_arg,
        enable_cmd_safety_arg,
        enable_final_cmd_check_arg,
        enable_fault_injector_arg,
        fault_scenario_arg,
        fault_seed_arg,
        lane_detection_node,
        lane_costmap,
        lane_costmap_fault,
        lane_fault_node,
        lane_memory_node,
        cmd_safety_node,
        # pothole_costmap,  # Disabled 
    ])
