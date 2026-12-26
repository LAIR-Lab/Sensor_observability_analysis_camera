from glob import glob

from setuptools import setup

package_name = "soa_general"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Arya Pangging",
    maintainer_email="panggingarya@gmail.com",
    description="SOA for any number of cameras and points of interest",
    license="MIT",
    entry_points={"console_scripts": [
        "jacobian_node = soa_general.jacobian_node:main",
        "controller_node = soa_general.controller_node:main",
        "sphere_node = soa_general.sphere_node:main",
    ]},
)
