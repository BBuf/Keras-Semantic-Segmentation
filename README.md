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

## Train a synthetic batch on CPU

The [original trainer](train.py) and [alternate trainer](new_train.py) share the same device selection. By default, each compiles the original model directly. Keras 2.2.4 [rejects replication with a device count of one](https://github.com/keras-team/keras/blob/2.2.4/keras/utils/multi_gpu_utils.py#L163-L166).

| Options | Model used for training |
| --- | --- |
| Defaults or `--gpu_count 1` | The original model, on a device selected by TensorFlow |
| `--gpu_count 2` | Keras replication across two visible GPUs |
| `--gpu_count 2 --multi_gpus False` | The original model without replication |

The [device tests](tests/test_training_devices.py) run with the Python standard library. Run `python -m unittest discover -s tests -v` from the repository root. The two-GPU case checks the wrapper call with a test double.

To exercise the historical dependencies, run the [CPU smoke test](tests/legacy_cpu.py) in a disposable x86-64 Linux container. Python 3.7, TensorFlow 1.x and this Keras version are legacy software. The command mounts the repository read-only and downloads packages into the temporary container.

```sh
docker run --rm -v "$PWD:/src:ro" -w /src python:3.7.17-bullseye \
  sh -ec 'python -m pip install -r tests/legacy-cpu.txt && python tests/legacy_cpu.py'
```

The test creates a 32 × 32 RGB fixture and a two-class mask with pixel values 0 and 1. Each trainer receives one image for training and one for validation. The U-Net flattens its spatial dimensions into 1,024 positions with two scores each. After one epoch the check opens the HDF5 checkpoint and inspects the saved weights for non-finite values. This exercises the training and checkpoint path only. It cannot establish segmentation quality or multi-GPU behavior.

For real inputs, supply `data/<dataset_name>/train_image`, `train_label`, `test_image` and `test_label` under the same dataset directory. The [generator](data.py) pairs independently sorted filenames, so check that their order agrees. Store integer class IDs in the first channel and use masks at the network output resolution to avoid interpolating class IDs. The default dataset and trained Keras weights must be supplied separately.

## Historical setup

The recorded setup used two 2080 Ti GPUs, CUDA 10.0 and cuDNN 7. The historical notes preserve the model comparison, loss settings, deployment steps and references, including [image-segmentation-keras](https://github.com/divamgupta/image-segmentation-keras) and [keras2caffe](https://github.com/uhfband/keras2caffe). This project is kept available as a learning archive.
