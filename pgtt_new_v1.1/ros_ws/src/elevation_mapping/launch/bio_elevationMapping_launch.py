import os
import launch
import launch.actions
import launch.substitutions
import launch_ros.actions
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.parameter_descriptions import ParameterValue
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():

    share_dir = get_package_share_directory('elevation_mapping')
    config_dir = os.path.join(share_dir, 'config')
    list_params = [os.path.join(config_dir, path) for path in (
        'robots/build_in_odom.yaml', 'elevation_maps/long_range.yaml',
        'sensor_processors/perfect.yaml', 'postprocessing/postprocessor_pipeline.yaml',
    )]

    list_params.append({'stair_fusion.enabled': ParameterValue(
        launch.substitutions.LaunchConfiguration('stair_fusion'), value_type=bool)})

    def heightmap_stage(package, filename):
        path = os.path.join(get_package_share_directory(package), 'launch', filename)
        return launch.actions.IncludeLaunchDescription(
            PythonLaunchDescriptionSource(path),
            condition=IfCondition(launch.substitutions.LaunchConfiguration('with_heightmap')),
        )

    return launch.LaunchDescription(
        [
            launch.actions.DeclareLaunchArgument('with_heightmap', default_value='false'),
            launch.actions.DeclareLaunchArgument('stair_fusion', default_value='true'),
            launch.actions.DeclareLaunchArgument(
                'rviz', default_value='true' if os.environ.get('DISPLAY') else 'false'),
            launch_ros.actions.Node(
                package='elevation_mapping',
                executable='elevation_mapping',
                name='elevation_mapping',
                output='screen',
                parameters=list_params,
            ),
            heightmap_stage('grid_map_filter_node', 'filters_demo.launch.py'),
            heightmap_stage('heightmap_node', 'heightmap_launch.py'),
            launch_ros.actions.Node(
                condition=IfCondition(launch.substitutions.LaunchConfiguration('rviz')),
                package= 'rviz2',
                executable= 'rviz2',
                name= 'rviz',
                arguments= ['--display-config', os.path.join(share_dir, 'rviz2', 'bio_custom_rviz2.rviz')],
                output= 'screen'
            )
        ]
    )
