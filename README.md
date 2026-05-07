City-Scale 3D Engineering Geological Modelling Using Deep Learning with Bayesian Local Refinement
This repository provides code for stratigraphic interface depth prediction and
stratigraphic condition classification using UNet-style deep learning models
with IDW priors, geology, elevation from DTM, coordinate channels, and fault-aware
consistency regularization. An offshore boundary soft constraint is also included.
How to run
Edit dataset paths in `paths.py`.
Run train_predict.py in each stage.
You must run the stages sequentially from Stage I to Stage III.
