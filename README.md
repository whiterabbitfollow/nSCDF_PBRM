<p align="center">
<img src="demo.gif"/>
</p>


This is the project repository for the paper:

__A neural signed configuration distance function for path planning of picking manipulators__

A preview version can be found at: https://arxiv.org/abs/2502.16205

For proprietary reasons, the robots used in the paper are not included in this repo. We instead provide a 3 DOF demo manipulator.

## Overview of repository
```bash
.
├── data
│   ├── common
│   └── demo
├── learn
│   └── demo
├── manipulators
│   └── demo
├── path_planning
└── pbrm
```

## Demo robot example

### Setup and installation
0. Create virtual environment and add repo root directory to PYTHONPATH 

`
export PYTHONPATH="$(pwd):$PYTHONPATH
`


1. Install requirements.txt

`
pip install -r requirements.txt
`

2. __Optional:__ If you want to train nSCDF locally, install pytorch with GPU support and tensorboardX. Run data generation and learning:

`
bash run_learning_pipline.sh
`

3. Install pytorch with CPU version.

`
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu
`
### Run example
Run example by following command:

`
python path_planning/run_example.py
`

The example shows the following visualizations:
1) Configuration space: 
   1) Obstacle region (gray)
   2) Safe balls (transparent red) 
   3) Path along centerline (red) 
   4) Optimized path in corridor (green) 
2) World space:
   1) Obstacles (gray)
   2) Start configuration (transparent red) 
   3) Goal configuration (transparent green) 
   4) Configuration along optimized path (gray)
