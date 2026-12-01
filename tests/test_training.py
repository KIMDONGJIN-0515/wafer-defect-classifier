"""네트워크/실제 데이터 없이 모델 학습 계약을 확인: python -m unittest discover -s tests."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import ResNetConfig

from wafer import CLASSES
from wafer.model import build_model, prepare_inputs
from wafer.train import augment_maps, class_weights, main, validate_split, validation_scores


class TrainingTest(unittest.TestCase):
    def test_resume_matches_uninterrupted_training(self):
        import contextlib
        import io
        maps = np.random.default_rng(1).integers(0, 3, (19, 64, 64), dtype=np.uint8)
        split = (maps, np.arange(19) % 9)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'source'
            ResNetConfig(embedding_size=8, depths=[1, 1, 1, 1],
                         hidden_sizes=[8, 16, 32, 64], layer_type='basic').save_pretrained(source)
            def run(output, epochs, resume=False, min_epochs=1, patience=12):
                argv = ['train', '--model-name', str(source), '--random-init', '--augment',
                        '--device', 'cpu', '--batch-size', '9', '--epochs', str(epochs),
                        '--min-epochs', str(min_epochs), '--patience', str(patience), '--output', str(output)]
                if resume:
                    argv.append('--resume')
                with patch('sys.argv', argv), patch('wafer.train.load_dataset', return_value=(split, split, (None, None))):
                    with contextlib.redirect_stdout(io.StringIO()):
                        main()
                return torch.load(output / 'last_training.pt', weights_only=True)
            continuous = run(Path(tmp) / 'continuous', 2)
            run(Path(tmp) / 'resumed', 1)
            resumed = run(Path(tmp) / 'resumed', 2, resume=True)
            for key in continuous['model']:
                self.assertTrue(torch.equal(continuous['model'][key], resumed['model'][key]), key)
            self.assertEqual(continuous['history'][-1]['train_loss'], resumed['history'][-1]['train_loss'])
            self.assertEqual(resumed['history'][-1]['train_examples_seen'], 19)
            self.assertEqual(sum(resumed['config']['class_counts']['train'].values()), 19)
            self.assertEqual(resumed['config']['class_counts']['train']['Center'], 3)
            with patch('wafer.train.validation_scores', return_value={'macro_f1': 0.5, 'accuracy': 0.5}):
                plateau = run(Path(tmp) / 'plateau', 10, min_epochs=8, patience=4)
            self.assertEqual(plateau['epoch'], 8)  # minimum epoch floor is respected
            self.assertAlmostEqual(plateau['history'][5]['learning_rate'], 3e-5)
            import json
            summary = json.loads((Path(tmp) / 'plateau/training_summary.json').read_text())
            self.assertEqual(summary['stop_reason'], 'validation_plateau')
            completed = run(Path(tmp) / 'plateau', 10, resume=True, min_epochs=8, patience=4)
            self.assertEqual(completed['epoch'], 8)  # resume must not bypass an already met stop criterion

    def test_augmentation_preserves_each_map(self):
        maps = torch.arange(32 * 64 * 64).reshape(32, 64, 64)
        output = augment_maps(maps, torch.Generator().manual_seed(42))
        self.assertTrue(torch.equal(output, augment_maps(maps, torch.Generator().manual_seed(42))))
        for original, transformed in zip(maps, output):
            variants = [torch.rot90(original, k, (-2, -1)) for k in range(4)]
            variants += [v.flip(-1) for v in variants]
            self.assertTrue(any(torch.equal(transformed, v) for v in variants))
        self.assertFalse(torch.equal(output, maps))

    def test_input_and_weights(self):
        maps = np.zeros((9, 64, 64), dtype=np.uint8)
        labels = np.arange(9)
        self.assertEqual(len(validate_split(maps, labels)), 9)
        self.assertEqual(prepare_inputs(maps).shape, (9, 3, 64, 64))
        self.assertTrue(torch.allclose(class_weights(labels), torch.ones(9)))
        weighted_labels = np.concatenate([labels, [0, 0]])
        self.assertAlmostEqual(class_weights(weighted_labels)[1].item() /
                               class_weights(weighted_labels)[0].item(), 3)
        with self.assertRaises(ValueError):
            validate_split(maps, labels.astype(float))
        with self.assertRaises(ValueError):
            prepare_inputs(np.full((1, 64, 64), 3))
        with self.assertRaises(ValueError):
            class_weights([0, 1])

    def test_training_save_reload_and_metrics(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'config'
            ResNetConfig(depths=[2, 2, 2, 2], hidden_sizes=[64, 128, 256, 512],
                         layer_type='basic').save_pretrained(source)
            model = build_model(pretrained=False, model_name=source)
            pixels = prepare_inputs(torch.randint(0, 3, (2, 64, 64)))
            before = model.classifier[1].weight.detach().clone()
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            loss = torch.nn.functional.cross_entropy(model(pixel_values=pixels).logits,
                                                     torch.tensor([0, 8]))
            loss.backward()
            optimizer.step()
            self.assertFalse(torch.equal(before, model.classifier[1].weight))
            model.eval()
            with torch.no_grad():
                expected = model(pixel_values=pixels).logits
            saved = Path(tmp) / 'saved'
            model.save_pretrained(saved)
            restored = build_model(model_name=saved).eval()
            with torch.no_grad():
                self.assertTrue(torch.allclose(expected, restored(pixel_values=pixels).logits))
            self.assertEqual(list(restored.config.id2label.values()), CLASSES)

        class Perfect(torch.nn.Module):
            def forward(self, pixel_values):
                from types import SimpleNamespace
                return SimpleNamespace(logits=torch.eye(9))

        loader = [(torch.zeros(9, 64, 64), torch.arange(9))]
        self.assertEqual(validation_scores(Perfect(), loader, 'cpu')['macro_f1'], 1.0)


if __name__ == '__main__':
    unittest.main()
