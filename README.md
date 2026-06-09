# City-Scale 3D Engineering Geological Modelling Using Deep Learning with Bayesian Local Refinement

This repository provides code for stratigraphic interface depth prediction and
stratigraphic condition classification using UNet-style deep learning models
with IDW priors, geology, elevation from DTM, coordinate channels, and fault-aware
consistency regularization. An offshore boundary soft constraint is also included.
Spatial correlation is also explicitly considered.

## Usage Permission

The use of this repository, including but not limited to the source code,
implementation details, trained models, scripts, and associated materials,
requires prior written permission from the authors.

For permission requests, please contact:

- zzhaocf@connect.ust.hk (Zening Zhao)
- cezhangl@ust.hk (Limin Zhang)

## How to run

1. Edit dataset paths in `paths.py`.
2. Run `train_predict.py` in each stage.
3. Run the stages sequentially from Stage I to Stage III.
