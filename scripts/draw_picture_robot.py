#!/usr/bin/env python3
from __future__ import print_function

import sys
import copy
import rospy
import moveit_commander
import moveit_msgs.msg
import geometry_msgs.msg
from math import sqrt, fabs, cos
from moveit_commander.conversions import pose_to_list
import csv
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from mpl_toolkits import mplot3d


def compute_cartesian_compat(move_group, waypoints, eef_step=0.01, jump_threshold=0.0, avoid_collisions=True):
    """
    Noetic API: compute_cartesian_path(waypoints, eef_step, avoid_collisions[bool], [constraints])
    Older API : compute_cartesian_path(waypoints, eef_step, jump_threshold[float])
    """
    try:
        # Noetic+
        return move_group.compute_cartesian_path(waypoints, eef_step, avoid_collisions)
    except TypeError:
        # Melodic/older
        return move_group.compute_cartesian_path(waypoints, eef_step, jump_threshold)

def dist(p, q):
    return sqrt(sum((p_i - q_i) ** 2.0 for p_i, q_i in zip(p, q)))

def all_close(goal, actual, tolerance):
    if type(goal) is list:
        for i in range(len(goal)):
            if abs(actual[i] - goal[i]) > tolerance:
                return False
    elif type(goal) is geometry_msgs.msg.PoseStamped:
        return all_close(goal.pose, actual.pose, tolerance)
    elif type(goal) is geometry_msgs.msg.Pose:
        x0, y0, z0, qx0, qy0, qz0, qw0 = pose_to_list(actual)
        x1, y1, z1, qx1, qy1, qz1, qw1 = pose_to_list(goal)
        d = dist((x1, y1, z1), (x0, y0, z0))
        cos_phi_half = fabs(qx0*qx1 + qy0*qy1 + qz0*qz1 + qw0*qw1)
        return d <= tolerance and cos_phi_half >= cos(tolerance/2.0)
    return True




class MoveGroupPythonInterfaceTutorial(object):
    def __init__(self):
        super(MoveGroupPythonInterfaceTutorial, self).__init__()

        moveit_commander.roscpp_initialize(sys.argv)
        rospy.init_node("move_group_python_interface_tutorial", anonymous=True)

        robot = moveit_commander.RobotCommander()
        scene = moveit_commander.PlanningSceneInterface()
        group_name = "manipulator"
        move_group = moveit_commander.MoveGroupCommander(group_name)
        move_group.set_end_effector_link("tcp")  # statt tool0
        print("TCP Link: ", move_group.get_end_effector_link())

        display_trajectory_publisher = rospy.Publisher(
            "/move_group/display_planned_path",
            moveit_msgs.msg.DisplayTrajectory,
            queue_size=20,
        )
        self.poseArray_publisher = rospy.Publisher("waypoints", geometry_msgs.msg.PoseArray, queue_size=20)

        #planning_frame = move_group.get_planning_frame()
        planning_frame = os.getenv("PSIM_FRAME", "world")
        print("============ Planning frame: %s" % planning_frame)
        eef_link = move_group.get_end_effector_link()
        print("============ End effector link: %s" % eef_link)
        group_names = robot.get_group_names()
        print("============ Available Planning Groups:", robot.get_group_names())
        print("============ Printing robot state")
        print(robot.get_current_state()); print("")

        self.box_name = ""
        self.robot = robot
        self.scene = scene
        self.move_group = move_group
        self.display_trajectory_publisher = display_trajectory_publisher
        self.planning_frame = planning_frame
        self.eef_link = eef_link
        self.group_names = group_names

    def process_image(self, img_path):
        img = cv2.imread(img_path)

        if img is None:
            raise FileNotFoundError(f"Image not found at path: {img_path}")

        blur = cv2.GaussianBlur(img, (5, 5), cv2.BORDER_DEFAULT)
        imgray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
        thresh_image = cv2.adaptiveThreshold(imgray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                            cv2.THRESH_BINARY, 11, 5)
        edged = cv2.Canny(thresh_image, 30, 200)
        contours, hierarchy = cv2.findContours(edged, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours_image = np.zeros(img.shape, dtype=np.uint8)
        cv2.drawContours(contours_image, contours, -1, (0, 255, 0), 3)

        print("Number of Contours found =", len(contours))
        print(np.array(contours).size)

        x_coord, y_coord, z_coord = [], [], []
        for cont in contours:
            pixel_pose = cont.reshape(-1, 2)
            x_coord.extend(pixel_pose[:, 1])
            y_coord.extend(pixel_pose[:, 0])
            z_coord.extend([0.0 for _ in pixel_pose])

            # Abhebepunkt am Ende jedes Konturs
            x_coord.append(pixel_pose[-1, 1])
            y_coord.append(pixel_pose[-1, 0])
            z_coord.append(0.1)

        print("Image size =", img.shape)

        # --- NEU: Punktebegrenzung unter Beibehaltung der z=0.1 Punkte ---
        MAX_POINTS = 700
        x_coord = np.array(x_coord)
        y_coord = np.array(y_coord)
        z_coord = np.array(z_coord)

        if len(x_coord) > MAX_POINTS:
            # Maske für die "wichtigen" Punkte mit z=0.1
            important_mask = z_coord > 0.05
            important_x = x_coord[important_mask]
            important_y = y_coord[important_mask]
            important_z = z_coord[important_mask]

            # Punkte, die reduziert werden dürfen (z=0)
            normal_mask = ~important_mask
            normal_x = x_coord[normal_mask]
            normal_y = y_coord[normal_mask]
            normal_z = z_coord[normal_mask]

            # Nur diese auf MAX_POINTS minus wichtige Punkte reduzieren
            remaining_slots = max(MAX_POINTS - len(important_x), 0)
            if len(normal_x) > remaining_slots:
                idx = np.linspace(0, len(normal_x) - 1, remaining_slots).astype(int)
                normal_x = normal_x[idx]
                normal_y = normal_y[idx]
                normal_z = normal_z[idx]

            # Wieder zusammenführen
            x_coord = np.concatenate((normal_x, important_x))
            y_coord = np.concatenate((normal_y, important_y))
            z_coord = np.concatenate((normal_z, important_z))

        print(f"Number of points after limiting = {len(x_coord)}")
        # --- ENDE NEU ---

        # Skalierung auf reale Maße
        x_coord = (-min(x_coord) + x_coord) / (max(x_coord) - min(x_coord)) * 0.210
        y_coord = (-min(y_coord) + y_coord) / (max(y_coord) - min(y_coord)) * 0.290

        waypoints = []
        origin_x, origin_y, origin_z = -0.05, 0.44, 0.0

        for x, y, z in zip(x_coord, y_coord, z_coord):
            pose = copy.deepcopy(self.move_group.get_current_pose().pose)
            pose.position.x = origin_x + x
            pose.position.y = origin_y + y
            pose.position.z = origin_z + z
            waypoints.append(pose)

        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(x_coord, y_coord, z_coord)
        plt.show()

        return waypoints


    def go_to_joint_state(self):
        move_group = self.move_group
        joint_goal = move_group.get_current_joint_values()
        joint_goal[:] = [0.938, -0.635,1.782,-0.838,-0.238,2.426]
        move_group.go(joint_goal, wait=True)
        move_group.stop()
        return all_close(joint_goal, move_group.get_current_joint_values(), 0.01)

    def go_to_pose_goal(self):
        move_group = self.move_group
        pose_goal = geometry_msgs.msg.Pose()
        pose_goal.orientation.w = 1.0
        pose_goal.position.x = 0.3
        pose_goal.position.y = 0.0
        pose_goal.position.z = 0.0
        move_group.set_pose_target(pose_goal)
        move_group.go(wait=True)
        move_group.stop()
        move_group.clear_pose_targets()
        current_pose = self.move_group.get_current_pose().pose
        return all_close(pose_goal, current_pose, 0.01)


    def plan_cartesian_path(self, waypoints, scale=1.0):
        move_group = self.move_group

        # start from current pose and keep current orientation
        move_group.set_start_state_to_current_state()
        #wpose = move_group.get_current_pose().pose

        # small, reachable, relative offsets (5 cm)
        #wpose.position.z += 0.05; waypoints.append(copy.deepcopy(wpose))
        #wpose.position.y += 0.05; waypoints.append(copy.deepcopy(wpose))
        #wpose.position.x += 0.05; waypoints.append(copy.deepcopy(wpose))
        
        

        # publish waypoints (RViz: add a PoseArray display on /waypoints)
        poses = geometry_msgs.msg.PoseArray()
        poses.header.frame_id = self.move_group.get_planning_frame()
        #poses.header.stamp = rospy.Time.now()
        poses.poses =  list(waypoints)
        self.poseArray_publisher.publish(poses)

        # compute path (Noetic-compatible wrapper)
        plan, fraction = compute_cartesian_compat(move_group, waypoints, 0.01, 0.0, True)
        rospy.loginfo("Cartesian fraction: %.3f   points in raw plan: %d",
                      fraction,
                      len(plan.joint_trajectory.points) if plan and plan.joint_trajectory.points else 0)

        return plan, fraction


    def display_trajectory(self, plan):
        robot = self.robot
        display_trajectory = moveit_msgs.msg.DisplayTrajectory()
        display_trajectory.trajectory_start = robot.get_current_state()
        display_trajectory.trajectory.append(plan)
        self.display_trajectory_publisher.publish(display_trajectory)

    def execute_plan(self, plan):
        self.move_group.execute(plan, wait=True)

    def wait_for_state_update(self, box_is_known=False, box_is_attached=False, timeout=4):
        box_name = self.box_name
        scene = self.scene
        start = rospy.get_time()
        seconds = rospy.get_time()
        while (seconds - start < timeout) and not rospy.is_shutdown():
            attached_objects = scene.get_attached_objects([box_name])
            is_attached = len(attached_objects.keys()) > 0
            is_known = box_name in scene.get_known_object_names()
            if (box_is_attached == is_attached) and (box_is_known == is_known):
                return True
            rospy.sleep(0.1)
            seconds = rospy.get_time()
        return False

    def add_wall(self, name, x, y, z, ox, oy, oz, timeout=4):
        wall_pose = geometry_msgs.msg.PoseStamped()
        wall_pose.header.frame_id = self.planning_frame   # z.B. base_link oder world
        wall_pose.pose.orientation.w = 1.0
        wall_pose.pose.position.x = x  # vor dem Roboter
        wall_pose.pose.position.y = y
        wall_pose.pose.position.z = z   # Mitte der Wand

        wall_name = name
        # sehr dünn in x, breit in y, hoch in z -> wie Wand
        self.scene.add_box(wall_name, wall_pose, size=(ox, oy, oz))
        self.box_name = wall_name
        return self.wait_for_state_update(box_is_known=True, timeout=timeout)

    def add_box(self, timeout=4):
        box_pose = geometry_msgs.msg.PoseStamped()
        box_pose.header.frame_id = "tool0"   # UR5 EE link
        box_pose.pose.orientation.w = 1.0
        box_pose.pose.position.z = 0.11
        box_name = "box"
        self.scene.add_box(box_name, box_pose, size=(0.075, 0.075, 0.075))
        self.box_name = box_name
        return self.wait_for_state_update(box_is_known=True, timeout=timeout)

    def attach_box(self, timeout=4):
        robot = self.robot
        scene = self.scene
        eef_link = self.eef_link
        box_name = self.box_name
        grasping_group = "endeffector"
        try:
            touch_links = robot.get_link_names(group=grasping_group)
        except Exception:
            touch_links = [eef_link]
        scene.attach_box(eef_link, box_name, touch_links=touch_links)
        return self.wait_for_state_update(box_is_attached=True, box_is_known=False, timeout=timeout)

    def detach_box(self, timeout=4):
        scene = self.scene
        eef_link = self.eef_link
        scene.remove_attached_object(eef_link, name=self.box_name)
        return self.wait_for_state_update(box_is_known=True, box_is_attached=False, timeout=timeout)

    def remove_box(self, timeout=4):
        scene = self.scene
        scene.remove_world_object(self.box_name)
        return self.wait_for_state_update(box_is_attached=False, box_is_known=False, timeout=timeout)

def main():
    try:
        print("")
        print("----------------------------------------------------------")
        print("Welcome to the MoveIt MoveGroup Python Interface Tutorial")
        print("----------------------------------------------------------")
        print("Press Ctrl-D to exit at any time\n")
        input("============ Press `Enter` to begin the tutorial by setting up the moveit_commander ...")
        tutorial = MoveGroupPythonInterfaceTutorial()
        tutorial.go_to_joint_state()
        tutorial.remove_box()
        tutorial.add_wall( "wall_pc", 0, 0.9, 0.5, 1.0, 0.01, 1.0)
        tutorial.add_wall("floor", 0, 0, -0.006, 2.0, 2.0, 0.01)
        #tutorial.add_wall("wall_harald", -0.3, 0, 0.5, 0.01, 2.0, 1.0)
        tutorial.add_wall("wall_dont_kill_student", 0, -0.4, 0.5, 1.0, 0.01, 1.0)


        input("============ Press `Enter` to plan and display a Cartesian path ...")
        img_path = os.path.join(os.path.dirname(__file__), "isbjorn.jpg")
        waypoints = tutorial.process_image(img_path)
        cartesian_plan, fraction = tutorial.plan_cartesian_path(waypoints)

        input("============ Press `Enter` to display a saved trajectory ...")
        tutorial.display_trajectory(cartesian_plan)

        input("============ Press `Enter` to execute a saved path ...")
        # retime for proper timestamps then execute if non-empty
        mg = tutorial.move_group
        rt = mg.retime_trajectory(tutorial.robot.get_current_state(), cartesian_plan, 1.0, 1.0)
        if rt.joint_trajectory.points:
            tutorial.execute_plan(rt)
        else:
            rospy.logwarn("Retimed trajectory has 0 points => skipping execute.")

        # Optional scene ops (safe defaults):
        # input("============ Press `Enter` to add a box to the planning scene ...")
        # tutorial.add_box()
        # input("============ Press `Enter` to detach and remove the box ...")
        # tutorial.detach_box(); tutorial.remove_box()

        print("============ Python tutorial demo complete!")
    except rospy.ROSInterruptException:
        return
    except KeyboardInterrupt:
        return

if __name__ == "__main__":
    main()
