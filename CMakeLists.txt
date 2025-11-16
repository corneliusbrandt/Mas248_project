cmake_minimum_required(VERSION 3.0.2)
project(mas248)

find_package(catkin REQUIRED)

catkin_package()

catkin_install_python(PROGRAMS
	scripts/collision_scene_example.py
  	scripts/move_group_python_interface_tutorial.py
	scripts/process_image.py
	scripts/process_image_2.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY
  	config
  	launch
  	urdf
	scripts
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
