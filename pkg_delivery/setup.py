from setuptools import find_packages, setup

package_name = 'pkg_delivery'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='mrangh',
    maintainer_email='marcoantonioranghetti@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            "mangalarga = pkg_delivery.mangalarga:mangalarga",
            "bat = pkg_delivery.battery_telemetry.voltage_publisher:main"
        ],
    }
)
