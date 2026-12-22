"""Read two pinned public MATLAB eye networks; execute their frozen DAG in PyTorch.

Research conversion only. No MATLAB code, saved callbacks or training workspaces
are executed. A successful export is not proof of MATLAB numerical equivalence.
"""
from collections import Counter
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from beautystudio.model_store import digest

UPSTREAM = 'https://github.com/gnousias/blink_detection_and_classification'
REVISION = '8492c38175324258260a03d228e9d17cf1b70c73'
MAT_MODELS = {
    'eyelid': {'bytes': 19786941, 'sha256': '79e7b210679ddf7fc8809079ecb28969bdf679fd6fe6c60e6ea5059fd0ddce19'},
    'iris': {'bytes': 19480635, 'sha256': '2ac14fd4a503df0f72cc1f6ed0309cbb6b5de52c3b15b7a6f6b8e777fc6f6e38'},
}


def record(value):
    if not isinstance(value, np.ndarray) or value.shape != (1, 1) or not value.dtype.names:
        raise ValueError('Expected a scalar MATLAB record.')
    return {name: value[name][0, 0] for name in value.dtype.names}


def string(value):
    array = np.asarray(value)
    if array.size != 1 or array.dtype.kind not in 'US':
        raise ValueError('Expected one MATLAB string.')
    return str(array.item())


def integers(value, size):
    array = np.asarray(value).reshape(-1)
    if array.size != size or not np.isfinite(array).all() or not np.array_equal(array, array.astype(np.int64)):
        raise ValueError('Invalid integer layer dimensions.')
    return tuple(int(item) for item in array)


def numeric(value):
    array = np.asarray(value)
    if array.dtype.kind not in 'fiu' or not np.isfinite(array).all():
        raise ValueError('Invalid numeric layer weights.')
    return np.ascontiguousarray(array, dtype=np.float32)


def learnable(value):
    return numeric(record(value)['Value'])


def convert_conv_weights(weights, groups=1, transposed=False):
    """MATLAB HWIO / HWIFG / HWOI to the corresponding PyTorch layouts."""
    weights = numeric(weights)
    if transposed:
        if groups != 1 or weights.ndim != 4:
            raise ValueError('Unsupported transposed filter layout.')
        return np.ascontiguousarray(weights.transpose(3, 2, 0, 1))
    # These R2020-era saved layers flatten group/output into the last axis.
    # Newer documented MATLAB layouts may retain the separate fifth axis.
    if weights.ndim == 4 and groups >= 1 and weights.shape[-1] % groups == 0:
        return np.ascontiguousarray(weights.transpose(3, 2, 0, 1))
    if weights.ndim != 5 or weights.shape[-1] != groups:
        raise ValueError('Unsupported grouped filter layout.')
    height, width, inputs, outputs, _ = weights.shape
    return np.ascontiguousarray(weights.transpose(4, 3, 2, 0, 1).reshape(groups * outputs, inputs, height, width))


def crop_edges(image, amounts):
    top, bottom, left, right = amounts
    if min(amounts) < 0 or top + bottom >= image.shape[-2] or left + right >= image.shape[-1]:
        raise ValueError('Invalid explicit feature crop.')
    return image[..., top:image.shape[-2] - bottom, left:image.shape[-1] - right]


class FrozenEyeLayer(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.name = string(values['Name'])
        self.inputs = 1
        if 'InputSize' in values:
            self.kind, self.inputs = 'input', 0
            if integers(values['InputSize'], 3) != (256, 256, 3):
                raise ValueError('Unsupported eye network input.')
            normalization = record(values['Normalization'])
            if string(normalization['Type']) != 'zscore':
                raise ValueError('Unsupported image normalization.')
            mean, std = numeric(normalization['Mean']), numeric(normalization['Std'])
            if mean.shape != (1, 1, 3) or std.shape != mean.shape or (std <= 0).any():
                raise ValueError('Unsupported normalization statistics.')
            self.buffer('mean', mean.reshape(1, 3, 1, 1))
            self.buffer('std', std.reshape(1, 3, 1, 1))
        elif 'FilterSize' in values:
            self.kind = 'transposed' if 'CroppingMode' in values else 'conv'
            self.stride = integers(values['Stride'], 2)
            self.groups = integers(values['NumGroups'], 1)[0] if 'NumGroups' in values else 1
            weights = learnable(values['Weights'])
            if tuple(weights.shape[:2]) != integers(values['FilterSize'], 2) or min(self.stride) < 1:
                raise ValueError('Invalid convolution dimensions.')
            if self.kind == 'conv':
                self.dilation = integers(values['DilationFactor'], 2)
                self.padding = integers(values['PaddingSize'], 4)
                if string(values['PaddingMode']) not in ('same', 'manual') or min(self.padding) < 0:
                    raise ValueError('Unsupported padding.')
            else:
                self.cropping = integers(values['CroppingSize'], 4)
                if string(values['CroppingMode']) != 'manual' or integers(values['OutputSizeOffset'], 2) != (0, 0):
                    raise ValueError('Unsupported transposed convolution cropping.')
            converted = convert_conv_weights(weights, self.groups, self.kind == 'transposed')
            if 'NumGroups' in values:
                declared_inputs = integers(values['NumChannelsPerGroup'], 1)[0]
                declared_outputs = integers(values['NumFiltersPerGroup'], 1)[0] * self.groups
            else:
                declared_inputs = integers(values['NumChannels'], 1)[0]
                declared_outputs = integers(values['NumFilters'], 1)[0]
            expected = (declared_inputs, declared_outputs) if self.kind == 'transposed' else (declared_outputs, declared_inputs)
            if tuple(converted.shape[:2]) != expected:
                raise ValueError(f'Filter channels disagree with metadata: {self.name}')
            self.buffer('weight', converted)
            bias = learnable(values['Bias']).reshape(-1, order='F')
            outputs = converted.shape[1] if self.kind == 'transposed' else converted.shape[0]
            if bias.shape != (outputs,):
                raise ValueError('Invalid bias channel count.')
            self.buffer('bias', bias)
        elif 'TrainedMean' in values:
            self.kind = 'batch_norm'
            self.epsilon = float(np.asarray(values['Epsilon']).item())
            if not np.isfinite(self.epsilon) or self.epsilon <= 0 or integers(values['ChannelDim'], 1) != (3,):
                raise ValueError('Invalid batch normalization.')
            channels = integers(values['NumChannels'], 1)[0]
            for name, value in (('mean', values['TrainedMean']), ('variance', values['TrainedVariance']),
                                ('scale', learnable(values['Scale'])), ('offset', learnable(values['Offset']))):
                array = numeric(value).reshape(-1)
                if array.shape != (channels,) or (name == 'variance' and (array < 0).any()):
                    raise ValueError('Invalid batch normalization statistics.')
                self.buffer(name, array)
        elif 'Ceiling' in values:
            self.kind = 'clipped_relu'
            self.ceiling = float(np.asarray(values['Ceiling']).item())
            if self.ceiling != 6:
                raise ValueError('Unexpected clipped activation.')
        elif 'NumInputs' in values:
            self.inputs = integers(values['NumInputs'], 1)[0]
            if self.name in ('catAspp', 'dec_cat1'):
                self.kind = 'concat'
            elif re.fullmatch(r'block_\d+_add', self.name) and self.inputs == 2:
                self.kind = 'add'
            else:
                raise ValueError('Unknown multi-input layer.')
        elif 'Location' in values:
            self.kind, self.inputs = 'center_crop', 2
            if string(values['Location']) != 'auto' or string(values['Mode']) != 'centercrop':
                raise ValueError('Unsupported reference crop.')
        elif self.name == 'softmax-out' and integers(values['ChannelDim'], 1) == (3,):
            self.kind = 'softmax'
        elif self.name == 'classification':
            self.kind = 'identity'
            categories = values['Categories'].properties
            names = [string(item) for item in categories['categoryNames'].flat]
            if names != ['Iris', 'Background'] or integers(categories['codes'], 2) != (1, 2):
                raise ValueError('Unexpected output class order.')
        elif set(values) == {'Version', 'Name'} and re.fullmatch(r'(aspp_Relu_\d+|dec_relu\d+)', self.name):
            self.kind = 'relu'
        else:
            raise ValueError(f'Unsupported eye layer: {self.name}')

    def buffer(self, name, value):
        self.register_buffer(name, torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32)))

    def forward(self, *inputs):
        image = inputs[0]
        if self.kind == 'input':
            return (image - self.mean) / self.std
        if self.kind == 'conv':
            top, bottom, left, right = self.padding
            return F.conv2d(F.pad(image, (left, right, top, bottom)), self.weight, self.bias,
                            self.stride, dilation=self.dilation, groups=self.groups)
        if self.kind == 'transposed':
            return crop_edges(F.conv_transpose2d(image, self.weight, self.bias, self.stride), self.cropping)
        if self.kind == 'batch_norm':
            return F.batch_norm(image, self.mean, self.variance, self.scale, self.offset,
                                training=False, eps=self.epsilon)
        if self.kind == 'clipped_relu':
            return image.clamp(0, self.ceiling)
        if self.kind == 'relu':
            return F.relu(image)
        if self.kind == 'add':
            return inputs[0] + inputs[1]
        if self.kind == 'concat':
            return torch.cat(inputs, dim=1)
        if self.kind == 'center_crop':
            height, width = inputs[1].shape[-2:]
            dh, dw = image.shape[-2] - height, image.shape[-1] - width
            # The pinned 256x256 graph requires no odd reference crop. Reject an
            # unsupported case instead of guessing MATLAB's odd-offset convention.
            if dh < 0 or dw < 0 or dh % 2 or dw % 2:
                raise ValueError('Unsupported odd or negative reference crop.')
            return image[..., dh // 2:dh // 2 + height, dw // 2:dw // 2 + width]
        if self.kind == 'softmax':
            return torch.softmax(image, dim=1)
        return image


class FrozenEyeGraph(nn.Module):
    def __init__(self, layers, connections):
        super().__init__()
        self.layers = nn.ModuleList([FrozenEyeLayer(layer) for layer in layers])
        names = {layer.name: index for index, layer in enumerate(self.layers)}
        if len(names) != len(self.layers) or 'input_1' not in names or 'classification' not in names:
            raise ValueError('Invalid layer names.')
        incoming = [[] for _ in layers]
        for source, target in connections:
            name, *port = target.split('/')
            if source not in names or name not in names:
                raise ValueError('Missing graph endpoint.')
            order = 0
            if port:
                if len(port) != 1 or port[0] not in ('in', 'ref') and not re.fullmatch(r'in[1-9]\d*', port[0]):
                    raise ValueError('Invalid layer input port.')
                order = {'in': 0, 'ref': 1}.get(port[0], int(port[0][2:]) - 1 if port[0].startswith('in') and port[0] != 'in' else 0)
            incoming[names[name]].append((order, names[source]))
        self.dependencies = []
        for layer, entries in zip(self.layers, incoming, strict=True):
            entries.sort()
            if len(entries) != layer.inputs or [item[0] for item in entries] != list(range(layer.inputs)):
                raise ValueError(f'Wrong graph inputs: {layer.name}')
            self.dependencies.append(tuple(item[1] for item in entries))
        self.order, ready = [], set()
        while len(ready) < len(layers):
            added = [index for index, deps in enumerate(self.dependencies) if index not in ready and set(deps) <= ready]
            if not added:
                raise ValueError('Eye graph contains a cycle.')
            self.order.extend(added)
            ready.update(added)
        self.output_index = names['classification']
        self.summary = {'layers': len(layers), 'connections': len(connections),
                        'layer_kinds': dict(Counter(layer.kind for layer in self.layers)),
                        'normalization': 'zscore on RGB float32 in [0,255]',
                        'classes': ['Iris', 'Background'], 'foreground_channel': 0,
                        'matlab_runtime_equivalence_verified': False}

    def forward(self, image):
        values = {}
        for index in self.order:
            inputs = [values[parent] for parent in self.dependencies[index]]
            values[index] = self.layers[index](*(inputs or [image]))
        return values[self.output_index]


def load_eye_network(path: Path, kind: str):
    if kind not in MAT_MODELS or path.stat().st_size != MAT_MODELS[kind]['bytes'] or digest(path) != MAT_MODELS[kind]['sha256']:
        raise ValueError('Only the two pinned eye networks are supported.')
    from matio import load_from_mat  # Optional conversion dependency, never used by the local service.
    net = load_from_mat(str(path), raw_data=True, variable_names=['net'])['net']
    if net.classname != 'DAGNetwork':
        raise ValueError('Expected the published DAGNetwork.')
    graph = record(net.properties['any'])
    layers = [record(layer.properties['any']) for layer in graph['Layers'].flat]
    table = graph['Connections'].properties
    if [string(value) for value in table['varnames'].flat] != ['Source', 'Destination']:
        raise ValueError('Invalid connection table.')
    sources, destinations = table['data'].flat
    connections = [(string(a), string(b)) for a, b in zip(sources.flat, destinations.flat, strict=True)]
    model = FrozenEyeGraph(layers, connections).eval()
    if len(model.layers) != 186:
        raise ValueError('Unexpected eye network layer count.')
    return model
