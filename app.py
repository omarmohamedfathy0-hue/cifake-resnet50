"""Local inference for the CIFAKE notebook and three earlier detector experiments."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torchvision import models, transforms

DEFAULT_WEIGHTS = Path('artifacts/cifake-resnet50/best.pt')


def make_network(first_version):
    model = models.resnet50(weights=None)
    width = model.fc.in_features
    if first_version:
        model.fc = nn.Sequential(
            nn.Linear(width, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 2)
        )
    else:
        model.fc = nn.Sequential(
            nn.Linear(width, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 2),
        )
    return model


def read_state(path, legacy):
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Train the notebook or pass --weights.')
    if legacy == 'v2':
        # The original v2 artifact stored a whole model. Only opt in for a trusted copy.
        modules = [
            models.resnet.ResNet, models.resnet.Bottleneck, nn.Conv2d, nn.BatchNorm2d,
            nn.ReLU, nn.MaxPool2d, nn.Sequential, nn.AdaptiveAvgPool2d, nn.Linear,
            nn.BatchNorm1d, nn.Dropout, set,
        ]
        with torch.serialization.safe_globals(modules):
            saved = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(saved, models.resnet.ResNet):
            raise ValueError('The v2 option expects the original full ResNet model.')
        return saved.state_dict(), ['FAKE', 'REAL']

    saved = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(saved, dict):
        raise ValueError('Expected a checkpoint dictionary.')
    if legacy in ('v1', 'v3'):
        # Reproduce the class orders used by each legacy deployment.
        return saved, ['REAL', 'FAKE'] if legacy == 'v1' else ['FAKE', 'REAL']
    if legacy is not None:
        raise ValueError('Choose v1, v2 or v3 for earlier checkpoints.')
    labels = saved.get('classes')
    if (not isinstance(labels, (tuple, list)) or len(labels) != 2
            or not all(isinstance(c, str) and c.strip() for c in labels)
            or labels[0] == labels[1] or 'state_dict' not in saved):
        raise ValueError('Expected a notebook checkpoint with two distinct class names.')
    return saved['state_dict'], labels


def load_predictor(path, legacy=None):
    state, labels = read_state(Path(path), legacy)
    model = make_network(legacy == 'v1')
    model.load_state_dict(state, strict=True)
    model.eval()
    geometry = ([transforms.Resize((224, 224))] if legacy == 'v1' else
                [transforms.Resize((256, 256)), transforms.CenterCrop(224)])
    preprocess = transforms.Compose([
        *geometry, transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    @torch.inference_mode()
    def predict(image):
        if image is None:
            return {}
        tensor = preprocess(image.convert('RGB')).unsqueeze(0)
        probabilities = model(tensor)[0].softmax(0)
        if not torch.isfinite(probabilities).all():
            raise ValueError('The supplied weights produced non-finite scores.')
        return dict(zip(labels, probabilities.tolist(), strict=True))

    return predict


def build_interface(predictor, legacy=None):
    import gradio as gr

    note = 'Scores are uncalibrated. They cannot establish the authenticity of an image.'
    if legacy:
        note = f'Legacy {legacy} experiment. ' + note
    return gr.Interface(
        fn=predictor,
        inputs=gr.Image(type='pil', label='Test image'),
        outputs=gr.Label(num_top_classes=2, label='Model scores'),
        title='CIFAKE image classifier',
        description=note,
        flagging_mode='never',
        analytics_enabled=False,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, help='Path to a trusted local checkpoint')
    parser.add_argument('--legacy', choices=('v1', 'v2', 'v3'))
    args = parser.parse_args()
    if args.legacy and not args.weights:
        parser.error('--legacy requires --weights')
    predict = load_predictor(args.weights or DEFAULT_WEIGHTS, args.legacy)
    build_interface(predict, args.legacy).launch(server_name='127.0.0.1', share=False)
