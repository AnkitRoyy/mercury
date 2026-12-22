import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction, DeclareLaunchArgument, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, EqualsSubstitution, NotEqualsSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


# ─── Serial Port Defaults ────────────────────────────────────────────────────

LIDAR_PORT  = '/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_47bd82635cda7e44a9f4fb6e59533130-if00-port0'
ESP32_S3_PORT = '/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0'
GPS_PORT    = '/dev/serial/by-id/usb-u-blox_AG_-_www.u-blox.com_u-blox_GNSS_receiver-if00'
REALSENSE_SERIAL = ''

# To test higher res later:  pixel_format='mjpeg2rgb', 1280x720
# Alternative package:       ros-jazzy-v4l2-camera (handles MJPEG correctly)
#
# Angetube v4l2 control ranges:
#   auto_exposure            : 1=manual, 3=auto  (default=3)  ← set PRE-stream
#   exposure_time_absolute   : 1–5000 (100µs)    (default=100)← set PRE-stream
#   focus_automatic_continuous: bool             (default=1)  ← set PRE-stream
#   brightness               : 1–64              (default=30)
#   gain                     : 0–15              (default=0)
#   backlight_compensation   : 0–7               (default=0)
#   power_line_frequency     : 0=off,1=50Hz,2=60Hz (default=1)

CAM_DEVICE  = '/dev/video8'
CAM_WIDTH   = 640
CAM_HEIGHT  = 480
CAM_FPS     = 30
CAM_FORMAT  = 'yuyv2rgb'    # stable on Jazzy; switch to mjpeg2rgb once bug is resolved

PRE_CTRLS = [
    'auto_exposure=1',              # 1=manual
    
    'exposure_time_absolute=20',    # 100µs units; 20=2ms — daytime outdoor tuned
    'focus_automatic_continuous=0', # fixed focus
]

POST_CTRLS = [
    'brightness=64',                # range 1–64
    'gain=1',                       # range 0–15
    'backlight_compensation=1',     # backlight compensation enabled
    'power_line_frequency=1',       # 1=50Hz (India)
]


def generate_launch_description():

    # Large shared-memory segment so camera images aren't dropped (see config/fastdds.xml).
    # Must come before any node; an already-exported profile takes precedence.
    fastdds_profile = SetEnvironmentVariable(
        'FASTRTPS_DEFAULT_PROFILES_FILE',
        os.environ.get('FASTRTPS_DEFAULT_PROFILES_FILE') or
        os.path.join(get_package_share_directory('hardware'), 'config', 'fastdds.xml'),
    )

    video_device_arg = DeclareLaunchArgument('video_device', default_value=CAM_DEVICE)
    video_device     = LaunchConfiguration('video_device')
    video_path_arg   = DeclareLaunchArgument(
        'video_path',
        default_value='',
        description='Optional path to a recorded video file to publish on /camera/image_raw instead of usb_cam'
    )
    video_path       = LaunchConfiguration('video_path')
    video_loop_arg   = DeclareLaunchArgument(
        'video_loop',
        default_value='true',
        description='Loop video playback when using video_path'
    )
    video_loop       = LaunchConfiguration('video_loop')
    video_fps_arg    = DeclareLaunchArgument(
        'video_fps',
        default_value='0.0',
        description='Override video playback FPS when using video_path (0.0 = use source FPS)'
    )
    video_fps        = LaunchConfiguration('video_fps')

    use_live_cam = IfCondition(EqualsSubstitution(video_path, ''))
    use_video_cam = IfCondition(NotEqualsSubstitution(video_path, ''))

    pre_cam_setup = ExecuteProcess(
        condition=use_live_cam,
        cmd=['v4l2-ctl', ['--device=', video_device]] +
            [f'--set-ctrl={c}' for c in PRE_CTRLS],
        output='screen',
        name='pre_cam_setup',
    )

    fake_encoders = Node(
        package='hardware',
        executable='fake_encoders.py',
        name='fake_encoders',
        output='screen',
    )

    usb_cam = TimerAction(
        condition=use_live_cam,
        period=1.0,
        actions=[Node(
            package='usb_cam',
            executable='usb_cam_node_exe',
            name='usb_cam_node',
            output='screen',
            parameters=[{
                'video_device': video_device,
                'pixel_format': CAM_FORMAT,
                'image_width':  CAM_WIDTH,
                'image_height': CAM_HEIGHT,
                'framerate':    float(CAM_FPS),
                'brightness':   32,
                'gain':         0,
            }],
            remappings=[('image_raw', '/camera/image_raw')],
        )],
    )

    post_cam_ctrls = TimerAction(
        condition=use_live_cam,
        period=3.0,
        actions=[ExecuteProcess(
            cmd=['v4l2-ctl', ['--device=', video_device]] +
                [f'--set-ctrl={c}' for c in POST_CTRLS],
            output='screen',
            name='post_cam_ctrls',
        )],
    )

    video_cam = Node(
        condition=use_video_cam,
        package='hardware',
        executable='video_cam_node.py',
        name='video_cam_node',
        output='screen',
        parameters=[{
            'video_path': ParameterValue(video_path, value_type=str),
            'loop':       ParameterValue(video_loop, value_type=bool),
            'fps':        ParameterValue(video_fps, value_type=float),
            'width':      CAM_WIDTH,
            'height':     CAM_HEIGHT,
        }],
    )

    lidar_serial_port_arg  = DeclareLaunchArgument('lidar_serial_port',  default_value=LIDAR_PORT)
    esp32_s3_serial_port_arg = DeclareLaunchArgument('esp32_s3_serial_port', default_value=ESP32_S3_PORT)
    gps_serial_port_arg    = DeclareLaunchArgument('gps_serial_port',    default_value=GPS_PORT)
    publish_odom_tf_arg    = DeclareLaunchArgument(
        'publish_odom_tf',
        default_value='false',
        description='Publish odom->base_link TF directly from wheel_odom_node (keep false when EKF is active)'
    )
    swap_motors_arg = DeclareLaunchArgument(
        'swap_motors',
        default_value='false',
        description='Swap left and right motor channels if physically wired inverted'
    )

    lidar = Node(
        package='rplidar_ros',
        executable='rplidar_composition',
        name='rplidar_composition',
        output='screen',
        parameters=[{
            'serial_port':      LaunchConfiguration('lidar_serial_port'),
            'serial_baudrate':  256000,
            'frame_id':         'laser_link',
            'inverted':         False,
            'angle_compensate': True,
            'scan_mode':        'Standard',
        }],
    )

    realsense = Node(
        package='realsense2_camera',
        executable='realsense2_camera_node',
        name='realsense2_camera',
        output='screen',
        parameters=[{
            'serial_no':          REALSENSE_SERIAL,
            'enable_gyro':        True,
            'enable_accel':       True,
            'unite_imu_method':   2,       # 0=none, 1=copy, 2=linear_interpolation (recommended)
            'enable_color':       False,   # flip on if you also want RGB
            'enable_depth':       False,   # flip on if you also want depth
            'enable_infra1':      False,
            'enable_infra2':      False,
            'gyro_fps':           200,
            'accel_fps':          200,
        }],
        remappings=[('/camera/realsense2_camera/imu', '/imu'),
                    ('~/imu', '/imu')],   # realsense-ros 4.5x publishes on ~/imu
    )

    esp32_s3 = Node(
        package='hardware',
        executable='esp32_s3_driver.py',
        name='esp32_s3',
        output='screen',
        parameters=[{
            'wheel_radius':     0.16,
            'wheel_separation': 0.54,
            'max_wheel_rpm':    240.0,
            'max_angular_vel':  0.25,   # keep in sync with nav2 max_vel_theta
            'serial_port':      LaunchConfiguration('esp32_s3_serial_port'),
            'serial_baud':      115200,
            'enable_serial':    True,
            'enable_debug':     True,
            'swap_motors':      LaunchConfiguration('swap_motors'),
        }],
    )

    odom = Node(
        package='hardware',
        executable='wheel_odom_node.py',
        name='wheel_odom_node',
        output='screen',
        parameters=[{
            'wheel_radius':     0.16,
            'wheel_separation': 0.54,
            'publish_tf':       LaunchConfiguration('publish_odom_tf'),
        }],
    )

    gps = Node(
        package='nmea_navsat_driver',
        executable='nmea_serial_driver',
        name='gps',
        output='screen',
        parameters=[{
            'port':     LaunchConfiguration('gps_serial_port'),
            'baud':     38400,
            'frame_id': 'gps_link',
        }],
        remappings=[('fix', '/gps')],
    )


    # Removes RealSense gyro bias and zeroes yaw rate while idle -> /imu/filtered
    # (prevents the EKF from slowly spinning base_link when the robot is parked).
    imu_bias_filter = Node(
        package='hardware',
        executable='imu_bias_filter_node.py',
        name='imu_bias_filter_node',
        output='screen',
        parameters=[{
            'input_topic':  '/imu',
            'output_topic': '/imu/filtered',
        }],
    )

    return LaunchDescription([
        fastdds_profile,
        video_device_arg,
        video_path_arg,
        video_loop_arg,
        video_fps_arg,
        pre_cam_setup,
        # fake_encoders,      
        usb_cam,            
        post_cam_ctrls,
        video_cam,
        lidar_serial_port_arg, lidar,
        esp32_s3_serial_port_arg,
        publish_odom_tf_arg,
        swap_motors_arg,
        esp32_s3,
        odom,
        gps_serial_port_arg, gps,
        realsense,
        imu_bias_filter,
    ])
