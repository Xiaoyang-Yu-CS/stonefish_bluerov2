from launch_ros.actions import Node
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource

from ament_index_python import get_package_share_directory

def generate_launch_description():
    # include another launch file
    # Controller node (start first)
    controller_node = Node(
        package='stonefish_bluerov2',
        namespace='bluerov2',
        executable='bluerov_controller.py',
        name='bluerov2_controller',
        output='screen',
        emulate_tty='true',
    )

    # Include simulator launch after a short delay to ensure controller is up
    simulator_include = TimerAction(
        period=1.0,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(get_package_share_directory('stonefish_ros2') + '/launch/stonefish_simulator.launch.py'),
                launch_arguments={
                    'simulation_data': get_package_share_directory('stonefish_bluerov2')+'/data/',
                    'scenario_desc': get_package_share_directory('stonefish_bluerov2')+'/scenarios/bluerov2_sim_sea.scn',
                    'simulation_rate': '200.0',
                    'window_res_x': '768',
                    'window_res_y': '512',
                    'rendering_quality': 'low',
                }.items()
            )
        ]
    )

    rviz_node = TimerAction(
        period=3.0,
        actions=[
            Node(
                package='rviz2',
                executable='rviz2',
                name='rviz2',
                arguments=['-d', get_package_share_directory('stonefish_bluerov2') + '/config/bluerov2.rviz'],
            )
        ]
    )

    return LaunchDescription([
        controller_node,
        simulator_include,
        rviz_node,
    ])