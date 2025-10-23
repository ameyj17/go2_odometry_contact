from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution, LaunchConfiguration
from launch_ros.substitutions import FindPackageShare
from launch_ros.actions import Node


def generate_launch_description():
    state_publisher_launch_file = PathJoinSubstitution(
        [FindPackageShare("go2_odometry"), "launch", "go2_state_publisher.launch.py"]
    )

    contact_force_engage_arg = DeclareLaunchArgument(
        "contact_force_engage", default_value="25.0", description="Force (N) to declare stance contact"
    )
    contact_force_release_arg = DeclareLaunchArgument(
        "contact_force_release", default_value="15.0", description="Force (N) to release stance contact"
    )
    contact_filter_coeff_arg = DeclareLaunchArgument(
        "contact_filter_coeff", default_value="0.2", description="Alpha for filtered foot forces"
    )
    contact_timeout_sec_arg = DeclareLaunchArgument(
        "contact_timeout_sec", default_value="0.3", description="Timeout (s) before airborne hold"
    )
    freeze_during_contact_loss_arg = DeclareLaunchArgument(
        "freeze_during_contact_loss",
        default_value="true",
        description="Freeze propagation when airborne timeout elapses",
    )
    hold_position_during_contact_loss_arg = DeclareLaunchArgument(
        "hold_position_during_contact_loss",
        default_value="true",
        description="Keep last pose during airborne hold",
    )
    zero_velocity_during_contact_loss_arg = DeclareLaunchArgument(
        "zero_velocity_during_contact_loss",
        default_value="true",
        description="Zero velocity estimate during airborne hold",
    )
    airborne_covariance_scale_arg = DeclareLaunchArgument(
        "airborne_covariance_scale",
        default_value="25.0",
        description="Covariance multiplier applied in airborne hold",
    )
    reinit_on_full_contact_arg = DeclareLaunchArgument(
        "reinit_on_full_contact",
        default_value="true",
        description="Reinitialize filter when all feet regain contact",
    )
    contact_recovery_hysteresis_samples_arg = DeclareLaunchArgument(
        "contact_recovery_hysteresis_samples",
        default_value="5",
        description="Samples of full contact required to exit airborne hold",
    )

    return LaunchDescription(
        [
            contact_force_engage_arg,
            contact_force_release_arg,
            contact_filter_coeff_arg,
            contact_timeout_sec_arg,
            freeze_during_contact_loss_arg,
            hold_position_during_contact_loss_arg,
            zero_velocity_during_contact_loss_arg,
            airborne_covariance_scale_arg,
            reinit_on_full_contact_arg,
            contact_recovery_hysteresis_samples_arg,
            IncludeLaunchDescription(PythonLaunchDescriptionSource([state_publisher_launch_file])),
            Node(
                package="go2_odometry",
                executable="inekf_odom.py",
                name="inekf_odom",
                output="screen",
                parameters=[
                    {
                        "contact_force_engage": LaunchConfiguration("contact_force_engage"),
                        "contact_force_release": LaunchConfiguration("contact_force_release"),
                        "contact_filter_coeff": LaunchConfiguration("contact_filter_coeff"),
                        "contact_timeout_sec": LaunchConfiguration("contact_timeout_sec"),
                        "freeze_during_contact_loss": LaunchConfiguration("freeze_during_contact_loss"),
                        "hold_position_during_contact_loss": LaunchConfiguration(
                            "hold_position_during_contact_loss"
                        ),
                        "zero_velocity_during_contact_loss": LaunchConfiguration(
                            "zero_velocity_during_contact_loss"
                        ),
                        "airborne_covariance_scale": LaunchConfiguration("airborne_covariance_scale"),
                        "reinit_on_full_contact": LaunchConfiguration("reinit_on_full_contact"),
                        "contact_recovery_hysteresis_samples": LaunchConfiguration(
                            "contact_recovery_hysteresis_samples"
                        ),
                    }
                ],
            ),
        ]
    )
