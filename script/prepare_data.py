"""Rebuild the datasets that are too large to commit to GitHub.

Downloads MNIST and CIFAR-10 via torchvision and writes them in the formats the
course loaders expect:

  data/MLP_data/train.csv   label,pixel0..pixel783 per line (MNIST train split; the
                            committed test.csv is byte-identical to the MNIST test split)
  data/CNN_data/MNIST       pickle: {'train': [{'image': 28x28 uint8, 'label': int}, ...], 'test': [...]}
  data/CNN_data/CIFAR       pickle: same layout, 'image' is 32x32x3 uint8

Raw downloads are cached in data/raw/. Run from anywhere:

  python script/prepare_data.py            # everything
  python script/prepare_data.py mnist_csv  # only some targets
"""
import argparse
import os
import pickle

import numpy as np
from torchvision import datasets

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, 'data', 'raw')


def to_instances(images, labels):
    return [{'image': img, 'label': int(label)} for img, label in zip(images, labels)]


def dump_pickle(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(obj, f)
    print('wrote', os.path.relpath(path, ROOT))


def mnist_csv():
    train = datasets.MNIST(RAW, train=True, download=True)
    X = train.data.numpy().reshape(len(train), -1)
    y = train.targets.numpy()
    path = os.path.join(ROOT, 'data', 'MLP_data', 'train.csv')
    np.savetxt(path, np.column_stack([y, X]), fmt='%d', delimiter=',')
    print('wrote', os.path.relpath(path, ROOT))


def mnist_pickle():
    split = {s: datasets.MNIST(RAW, train=(s == 'train'), download=True) for s in ('train', 'test')}
    dump_pickle({s: to_instances(d.data.numpy(), d.targets.numpy()) for s, d in split.items()},
                os.path.join(ROOT, 'data', 'CNN_data', 'MNIST'))


def cifar_pickle():
    split = {s: datasets.CIFAR10(RAW, train=(s == 'train'), download=True) for s in ('train', 'test')}
    dump_pickle({s: to_instances(d.data, d.targets) for s, d in split.items()},
                os.path.join(ROOT, 'data', 'CNN_data', 'CIFAR'))


TARGETS = {'mnist_csv': mnist_csv, 'mnist': mnist_pickle, 'cifar': cifar_pickle}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('targets', nargs='*', metavar='target',
                        help='any of: ' + ', '.join(TARGETS) + ' (default: all)')
    targets = parser.parse_args().targets or list(TARGETS)
    unknown = set(targets) - set(TARGETS)
    if unknown:
        parser.error('unknown target(s): ' + ', '.join(sorted(unknown)))
    for target in targets:
        TARGETS[target]()
