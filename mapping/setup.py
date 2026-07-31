import os
from glob import glob
from setuptools import find_packages, setup

package_name = "mapping"


def _recursive_data_files(src_root: str, dest_root: str):
    entries = []
    for dirpath, _dirnames, filenames in os.walk(src_root):
        if not filenames:
            continue
        rel = os.path.relpath(dirpath, src_root)
        install_dir = os.path.join("share", package_name, dest_root, rel)
        if rel == ".":
            install_dir = os.path.join("share", package_name, dest_root)
        entries.append(
            (install_dir, [os.path.join(dirpath, f) for f in filenames])
        )
    return entries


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
        (
            os.path.join("share", package_name, "launch"),
            glob(os.path.join("launch", "*launch.py")),
        ),
        (
            os.path.join("share", package_name, "models"),
            glob("share/models/*"),
        ),
        *_recursive_data_files("simulation", "simulation"),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="samuel",
    maintainer_email="samuellimabraz@gmail.com",
    description="CBR 2026 Phase 1 Localization and Mapping",
    license="Apache-2.0",
    extras_require={"test": ["pytest"]},
    scripts=["scripts/mangalarga", "scripts/frames_to_video"],
)
