# Semantic segmentation in Keras

A historical collection of segmentation networks, losses and training experiments written for Keras 2.2.4 and TensorFlow 1.13.1.

![Street scenes and retinal images paired with segmentation examples from the original project](image/segdemo.png)

The original gallery pairs street scenes and retinal images with segmentation views. It does not identify a model for each panel. The [original experiment notes](https://github.com/BBuf/Keras-Semantic-Segmentation/blob/f51c3891b5ac3b71f68510a1aff0f1d7289040ef/README.md) include separate input/output pairs for small parts, CamVid and retinal imagery.

## Read a model

| Implementation | What to follow in the code |
| --- | --- |
| [ENet](Models/ENet.py) | Follow the downsampling and upsampling bottlenecks through the encoder and decoder. |
| [U-Net](Models/Unet.py) | Trace a high-resolution encoder feature into its matching decoder stage. |
| [PSPNet](Models/PSPNet.py) | Inspect how pooled features at different scales feed the final prediction. |

The [model directory](Models/) contains the full collection. To follow an experiment, start with the [image and label loader](data.py), then read the [training script](train.py), [metrics](metrics/metrics.py) and [inference script](test.py).

## Historical setup

The recorded setup used two 2080 Ti GPUs, CUDA 10.0 and cuDNN 7. The historical notes preserve the model comparison, loss settings, deployment steps and references, including [image-segmentation-keras](https://github.com/divamgupta/image-segmentation-keras) and [keras2caffe](https://github.com/uhfband/keras2caffe). This project is kept available as a learning archive.
