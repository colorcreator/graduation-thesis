from setuptools import find_packages, setup

package_name = 'ig_exploration'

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
    maintainer='koyamatomoki',
    maintainer_email='koyamatomoki@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
    'console_scripts': [
        'gmapping_entropy = ig_exploration.gmapping_entropy_node:main',
        'frontiers = ig_exploration.frontier_node:main',
        'info_gain = ig_exploration.info_gain_node:main',
    ],
},
)
