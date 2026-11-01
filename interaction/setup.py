from glob import glob

from setuptools import find_packages, setup

package_name = "interaction"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="lipedras",
    maintainer_email="lfljp@hotmail.com",
    description="CBR 2026 Phase 3 human interaction by hand gestures",
    license="Apache-2.0",
    extras_require={"test": ["pytest"]},
    entry_points={
        "console_scripts": [
            "sm_interaction = interaction.sm_interaction:main",
            "gesture_test = interaction.gesture_test:main",
        ],
    },
)
