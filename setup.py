import os

from setuptools import setup

package_name = "mpc_solarcar"


def collect_data_files(src_dir, *, excluded_dirs=()):
    collected = []
    if not os.path.isdir(src_dir):
        return collected
    excluded = {"__pycache__", *excluded_dirs}
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = [d for d in dirs if d not in excluded]
        if not files:
            continue
        collected.append((
            os.path.join("share", package_name, root),
            [os.path.join(root, f) for f in files],
        ))
    return collected


data_files = [
    ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
    ("share/" + package_name, ["package.xml"]),
]

for directory in ("launch", "maps", "templates", "dashboard", "config", "data"):
    data_files.extend(collect_data_files(directory))
# Source evidence is retained under inputs/external_docs, but ROS nodes never
# read it at runtime. Excluding it avoids copying large ZIP/PPTX/PDF evidence on
# every colcon build, especially across the WSL/OneDrive filesystem boundary.
data_files.extend(collect_data_files("inputs", excluded_dirs=("external_docs",)))
# Offline scripts and manuals are intentionally consumed from the GitHub/ZIP
# source tree. Installing them into share/ duplicates hundreds of generated
# files but provides no ROS runtime capability.

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=data_files,
    install_requires=[
        "setuptools",
        "numpy",
        "scipy",
        "pandas",
        "pyyaml",
        "matplotlib",
        "casadi",
    ],
    zip_safe=True,
    maintainer="you",
    maintainer_email="you@example.com",
    description="ROS2 nodes for solar car MPC with simulated GPS and a simple control panel.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "gps_sim_node = mpc_solarcar.gps_sim_node:main",
            "mpc_node = mpc_solarcar.mpc_node:main",
            "dashboard_node = mpc_solarcar.dashboard_node:main",
            "distance_node = mpc_solarcar.distance_node:main",
            "solar_logger_node = mpc_solarcar.solar_logger_node:main",
            "solar_preflight_node = mpc_solarcar.solar_preflight_node:main",
            "grade_node = mpc_solarcar.grade_node:main",
            "weather_fetch_node = mpc_solarcar.weather_fetch_node:main",
            "solar_autocal_node = mpc_solarcar.solar_autocal_node:main",
            "speed_command_bridge_node = mpc_solarcar.speed_command_bridge_node:main",
            "telemetry_text_bridge_node = mpc_solarcar.telemetry_text_bridge_node:main",
            "wind_correction_node = mpc_solarcar.wind_correction_node:main",
            "solar_state_node = mpc_solarcar.solar_state_node:main",
            "race_supervisor_node = mpc_solarcar.race_supervisor_node:main",
            "historical_telemetry_replay_node = mpc_solarcar.historical_telemetry_replay_node:main",
        ],
    },
)
