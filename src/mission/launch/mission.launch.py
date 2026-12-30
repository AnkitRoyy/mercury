from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import (
    PythonLaunchDescriptionSource,
)

from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution


def generate_launch_description():

    declare_params_file_arg = DeclareLaunchArgument(
        "params_file",
        default_value="mission_params.yaml",
        description="Mission parameters filename inside mission/config"
    )

    params_file = PathJoinSubstitution([
        FindPackageShare("mission"),
        "config",
        LaunchConfiguration("params_file"),
    ])

    mission_setup = Node(
        package="mission",
        executable="mission_setup",
        name="mission_setup",
        output="screen",
        parameters=[{
            "generated_yaml_path":
                params_file
        }]
    )

    watchdog = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare("watchdog_monitor"),
                "launch",
                "watchdog.launch.py"
            ])
        ),
        launch_arguments={
            "params_file":
                params_file
        }.items()
    )

    turret = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare("turret_vision"),
                "launch",
                "turret_vision.launch.py"
            ])
        )
    )

    waypoint_sender = Node(
        package="mission",
        executable="waypoint_sender",
        name="waypoint_sender",
        output="screen",
        parameters=[{
            "generated_yaml_path":
                params_file
        }]
    )

    start_mission_stack = RegisterEventHandler(
        OnProcessExit(
            target_action=mission_setup,
            on_exit=[
                watchdog,
                turret,
                waypoint_sender,
            ]
        )
    )

    return LaunchDescription([
        declare_params_file_arg,
        mission_setup,
        start_mission_stack,
    ])