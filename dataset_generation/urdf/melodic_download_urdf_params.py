import rospy
import sys
import re

rd = rospy.get_param('/robot_description')
if 'package://ur_description/' in rd:
    rd = re.sub('package://ur_description/','',rd)
if 'package://sawyer_description/' in rd:
    rd = re.sub('package://sawyer_description/','',rd)
if 'package://intera_tools_description/' in rd:
    rd = re.sub('package://intera_tools_description/','',rd)

with open(sys.argv[1], 'w') as f:
    f.write(rd)
f.close()
