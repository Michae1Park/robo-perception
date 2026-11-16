<p align="center">
  <h1 align="center">robo-perception</h1>
  <p align="center">
    <strong>Prompt-driven robotic pick-and-place with 3D vision</strong>
  </p>
  <p align="center">
    <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.12+-blue.svg" alt="Python 3.12+"></a>
    <a href="https://developer.nvidia.com/isaac/sim"><img src="https://img.shields.io/badge/Isaac%20Sim-6.1-76B900.svg?logo=nvidia&logoColor=white" alt="Isaac Sim 6.1"></a>
    <a href="https://docs.ros.org/en/jazzy/"><img src="https://img.shields.io/badge/ROS%202-Jazzy-22314E.svg?logo=ros" alt="ROS 2 Jazzy"></a>
    <a href="https://moveit.picknik.ai/"><img src="https://img.shields.io/badge/MoveIt-2-orange.svg" alt="MoveIt 2"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
  </p>
</p>

---

<p align="center">
  <b>Author:</b> <a href="https://michae1park.github.io">Michael Park</a>
</p>

---

## Overview

Show the robot one example image (or type a phrase), and it finds that object on the table, estimates its 6-DoF pose,
plans a grasp, and finds free space on a shelf to put it, with no object-specific training and no prior model of the
shelf.

![Isaac Sim cell: Franka Panda, table with YCB objects, shelf, fixed RealSense D455 on a tripod and a wrist-mounted D455](docs/sim/overview.png)

*Simulated cell (Isaac Sim 6.1): Franka Panda with lengthened fingers, a table of YCB objects, a metal pantry as the
place target, a fixed RealSense D455 over the table, and a wrist-mounted D455 that looks into the shelf.*

<p align="center"><br><b>Visual prompt</b><br></p>

<p align="center">
  <img src="docs/demo_image.gif" width="1280" alt="Visual prompt: an example image of a tomato soup can is chosen and boxed in the prompt UI, the robot finds the can lying on the table and puts it on the shelf; the sim on top, the prompt UI below"><br>
  <em>Example image of a tomato soup can → the can lying on the table, from the <a href="docs/GETTING_STARTED.md#terminal-3-option-a--web-page">Prompt UI</a>. Prompting at 1.5×, robot motion at 8×.</em>
</p>

<p align="center"><br><b>Text prompt</b><br></p>

<p align="center">
  <img src="docs/demo_text.gif" width="1280" alt="Text prompt: 'the yellow bottle' is typed into the prompt UI, the robot finds the mustard bottle and puts it on the shelf; the sim on top, the prompt UI below"><br>
  <em>Typed phrase "the yellow bottle" → mustard bottle. Prompting at 1.5×, robot motion at 8×.</em>
</p>

## What it does

- **Detects** the prompted object with YOLOE from an example image or a phrase.
- **Estimates** its 6-DoF pose with FoundationPose (Isaac ROS, TensorRT).
- **Finds** the table and its free space, and the shelf's boards and free space, with RANSAC.
- **Plans** a grasp and a placement together, then picks and places with MoveIt 2, driven by a behavior tree.

## Pipeline

![Pipeline: the prompt and two RGB-D cameras feed five stages (detect, pose, table, grasp, place); a grasp and a placement are chosen together, and the task manager executes the pick and the place with MoveIt 2](docs/pipeline.svg)

| Stage | Question it answers | Method | Runs as |
|---|---|---|---|
| 1 **Detect** | Where is the object I was shown? | YOLOE-seg, visual or text prompt → box + mask | Python node |
| 2 **Pose** | What is its exact 6-DoF pose? | FoundationPose (model-based, mask-initialised) | Isaac ROS, TensorRT, Docker |
| 3 **Table** | Where is the table, and what is free? | RANSAC plane + occupancy grid | C++ node |
| 4 **Grasp** | How should the gripper take it? | Parallel-jaw candidates + tilt / table / collision filter | Python node |
| 5 **Place** | Where on the shelf does it fit? | Sequential RANSAC for horizontal supports + free-space search | Python node, C++ RANSAC |
| **Choose together** | Which grasp suits which shelf spot? | The arm looks at the shelf before it picks; placements (upright first) are paired with grasps (least tilted first) | Task manager (BehaviorTree.CPP) |
| **Pick → Place** | How does the arm get there cleanly? | IK chained from one natural arm configuration (pick_ik); straight joint-space moves, else via home, STOMP or RRTConnect; the held object is part of the robot for collision checking | MoveIt 2 (pick_ik, Pilz, OMPL), ros2_control in Isaac Sim |

![Stages 1–5 on one scene](docs/pipeline_demo/stages.png)

## Docs

| Doc | What |
|---|---|
| [Getting started](docs/GETTING_STARTED.md) | Requirements, install, Docker, running the robot, remote viewing, stage playgrounds |
| [Stage 1: Detect](docs/STAGE1_DETECT.md) | Text / visual / prompt-free YOLOE, knobs, how the YOLOE head works |
| [Stage 2: Pose](docs/STAGE2_POSE.md) | FoundationPose hypotheses, refiner, scorer; mesh renderer |
| [Stage 3: Table](docs/STAGE3_SPATIAL.md) | RANSAC, table frame, occupancy grid |
| [Stage 4: Grasp](docs/STAGE4_GRASP.md) | Candidates, filter, object and gripper poses in every frame |
| [Stage 5: Place](docs/STAGE5_PLACE.md) | Shelf supports, headroom, placement candidates |
| [Simulation](docs/SIM.md) | Cell layout, gripper, cameras, datasets, livestream |
| [ROS 2 pipeline](docs/ROS.md) | Nodes, behavior tree, motion planning, FoundationPose container, episodes |

## Quick start

**Prerequisites**

- Ubuntu 24.04
- NVIDIA RTX GPU, 16 GB+ VRAM
- 32 GB RAM, 8 cores, 200 GB free disk (~100 GB download on first install)

**Installation**

```bash
# workstation: install (once)
git clone https://github.com/Michae1Park/robo-perception.git ~/workspace/robo-perception
cd ~/workspace/robo-perception
scripts/install.sh --compilescene   # --compilescene: compile the sim's shaders now, not on terminal 1's first start

# laptop: install (once) the Isaac Sim WebRTC Streaming Client
#   https://docs.isaacsim.omniverse.nvidia.com/latest/installation/download.html

# workstation, terminal 1
cd ~/workspace/robo-perception
.venv-sim/bin/python sim/ros_cell.py --livestream

# workstation, terminal 2
cd ~/workspace/robo-perception
source ros2/install/setup.bash && ros2 launch ppp_bringup all.launch.py eval:=true

# workstation, terminal 3
cd ~/workspace/robo-perception
source ros2/install/setup.bash && .venv/bin/python ui/prompt_ui.py

# laptop: Isaac Sim WebRTC Streaming Client -> Server: <server IP> (e.g. 192.168.33.1) -> Connect
#   needs TCP 49100 + UDP 47998 open (same LAN or VPN; an SSH tunnel will not work)
# laptop: browser -> http://<server IP>:8088   (or localhost:8088 through Cursor / ssh -L)
```

Docker deployment, each install step, remote viewing and troubleshooting: [Getting started](docs/GETTING_STARTED.md).

<details>
<summary><b>Results</b></summary>

| Stage | Measured |
|---|---|
| 1 Detect | Mustard bottle found from one example image, score 0.55, no false positives among 5 objects · ~17 ms / frame (L40S) |
| 2 Pose | Sim, vs. ground truth: **0.5–1.5°, < 1 mm** (upright bottle and a can lying on its side) · ~0.9 s / registration |
| 3 Table | Table plane from 52 % of the points; recovered bottle height 92 mm vs. 96 mm true (pose and plane agree) |
| 4 Grasp | 2 of 8 candidates feasible; best approaches 2° from vertical |
| 5 Place | The three visible pantry boards found at their true heights (−0.35 / 0.05 / 0.45 m) · 6 placements ranked by clearance · 0.2 s |
| Whole task | Randomised episodes, perception to placement: **mustard 10/10, tomato can 8/10** (stood upright, 10 episodes, two-board shelf) · 3/3 each in the pantry cell · 77 % of moves a single straight joint-space line · all five table objects: **10/15** in 3 episodes, every failure a carry into the filling pantry |


Stage-by-stage details, numbers and failure cases: each guide in [Docs](#docs).

</details>

<details>
<summary><b>Roadmap</b></summary>

| Phase | Goal | Status |
|---|---|---|
| 0 · Environment | ROS 2 Jazzy workspace, MoveIt 2, Isaac ROS 4.5 FoundationPose | ✅ |
| 1 · Sim ↔ ROS | Cameras, clock and ros2_control from Isaac Sim over ROS 2 | ✅ |
| 2 · Motion | MoveIt reaches both pick targets and the shelf | ✅ |
| 3 · Perception nodes | One node per stage; shared C++ RANSAC for stages 3 and 5 | ✅ |
| 4 · Task | Behavior tree: look at the shelf → pick from the table → place | ✅ |
| 4b · Clean motions | Reachable layout, longer fingers, chained IK + straight joint-space moves | ✅ 18/20 placed (was 9/16) |
| 5 · Robustness | Hand-eye calibration, sensor noise, vision checks, success rate over randomised episodes | 🗺️ Next |

</details>
