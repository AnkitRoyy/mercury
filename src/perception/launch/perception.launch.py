from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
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
    use_sim_time = LaunchConfiguration('use_sim_time')
    enable_lane_detection = LaunchConfiguration('enable_lane_detection')
    camera_hfov = LaunchConfiguration('camera_hfov')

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

    lane_costmap = Node(
        package='perception',
        executable='lane_costmap',
        name='lane_costmap',
        output='screen',
        parameters=[{
            'use_sim_time':   use_sim_time,

            # Map extent — must match global_costmap.yaml
            'map_width_m':    150.0,
            'map_height_m':   150.0,
            'resolution':      0.10,
            'map_origin_x':  -75.0,
            'map_origin_y':  -75.0,

            # Camera
            'camera_hfov':   ParameterValue(camera_hfov, value_type=float),
            'image_width':   640,
            'image_height':  480,
            'roi_top_frac':  0.35,

            # Detection
            'white_v_min':   170,
            'white_s_max':   60,
            'sample_rows':   30,

            # ── Pothole filter (minAreaRect aspect only) ─────────────────
            # blob_min_aspect is the ONLY shape filter used.
            # Potholes → minAreaRect aspect ≈ 1.0–1.8
            # Lane stripes (any angle/distance) → aspect ≥ 2.5
            # Works on straight roads AND curves.
            'blob_min_aspect':  2.5,
            'blob_min_area':    60,

            # Hough
            'hough_min_len':    20.0,
            'hough_max_gap':    40.0,
            'hough_threshold':  15,

            # Loose span sanity check — keep very low so short dashes pass
            'min_span_frac':    0.03,

            # Projection
            'lethal_band_px':   20,
            'obstacle_pixels_outside': 48,
            'free_pixels_inside':      32,

            # Performance (global_costmap updates at 2Hz; every 2nd frame keeps CPU free for Nav2 & SLAM)
            'publish_rate':     2.0,
            'process_every_n':  2,

            'blob_max_circularity' : 0.35,  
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
        lane_detection_node,
        lane_costmap,
        # pothole_costmap,  # Disabled 
    ])
