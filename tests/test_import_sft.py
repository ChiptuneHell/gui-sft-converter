import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from solvebind.import_sft import convert_episode, main, map_action


class ImportTests(unittest.TestCase):
    def test_original_tfrecord_crc_and_decode(self):
        import gzip
        import struct
        import io
        try:
            from tfrecord import example_pb2 as pb
            import google_crc32c
        except ImportError:
            self.skipTest('androidcontrol extra not installed')
        from solvebind.import_sft import androidcontrol_records, read_androidcontrol
        def crc(data):
            v = google_crc32c.value(data)
            return struct.pack('<I', (((v >> 15) | (v << 17)) + 0xa282ead8) & 0xffffffff)
        image = io.BytesIO()
        Image.new('RGB', (20, 30)).save(image, format='PNG')
        example = pb.Example()
        for key, values in {'goal': [b'Open app'], 'screenshots': [image.getvalue()] * 2,
                            'actions': [b'{"action_type":"navigate_home"}']}.items():
            example.features.feature[key].bytes_list.value.extend(values)
        for key, values in {'episode_id': [123], 'screenshot_widths': [20, 20],
                            'screenshot_heights': [30, 30]}.items():
            example.features.feature[key].int64_list.value.extend(values)
        data = example.SerializeToString()
        length = struct.pack('<Q', len(data))
        record = length + crc(length) + data + crc(data)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'shard'
            path.write_bytes(gzip.compress(record))
            episode = next(read_androidcontrol(path, Path(folder) / 'assets'))
            self.assertEqual(len(convert_episode(episode, source='androidcontrol', image_root=Path(folder))), 1)
            path.write_bytes(gzip.compress(record[:-1] + bytes([record[-1] ^ 1])))
            with self.assertRaisesRegex(ValueError, 'payload CRC'):
                list(androidcontrol_records(path))

    def test_path_sampling_and_invalid_paths(self):
        points = [[500, i] for i in range(100)]
        raw = {'action': 'SCROLL', 'info': [points[0], points[-1]], 'ps': repr(points)}
        value, _ = map_action(raw, 'guiodyssey', (200, 800), 'norm1000', False)
        self.assertEqual(len(value['args']['path']), 20)
        self.assertEqual(value['args']['path'][0], [500, 1])
        self.assertEqual(value['args']['path'][-1], [500, 98])
        raw['ps'] = '[(0, 0), (1, 1)]'
        with self.assertRaises(ValueError):
            map_action(raw, 'guiodyssey', (200, 800), 'norm1000', False)
        with self.assertRaises(ValueError):
            map_action({'action_type': 'click', 'x': True, 'y': 2}, 'androidcontrol', (20, 30), 'pixel', False)

    def test_remaining_action_mappings(self):
        from solvebind.actions import ActionSpace, PRIMITIVE_ACTIONS
        space = ActionSpace(PRIMITIVE_ACTIONS | {'wait', 'finish'}, ui_tree=False, coordinate_space='norm1000')
        cases = [
            ('androidcontrol', {'action_type': 'open_app', 'app_name': 'Clock'}, 'open_app'),
            ('androidcontrol', {'action_type': 'long_press', 'x': 2, 'y': 3}, 'long_press'),
            ('androidcontrol', {'action_type': 'wait'}, 'wait'),
            ('androidcontrol', {'action_type': 'scroll', 'direction': 'down'}, 'scroll'),
            ('guiodyssey', {'action': 'TEXT', 'info': 'hello'}, 'type'),
            ('guiodyssey', {'action': 'CLICK', 'info': 'KEY_APPSELECT'}, 'key'),
            ('guiodyssey', {'action': 'INCOMPLETE'}, 'finish'),
        ]
        for source, raw, expected in cases:
            with self.subTest(source=source, raw=raw):
                value, _ = map_action(raw, source, (200, 800), 'norm1000', False)
                self.assertEqual(space.parse(value).name, expected)
        with self.assertRaises(ValueError):
            map_action({'action_type': 'hover'}, 'androidcontrol', (200, 800), 'norm1000', False)

    def test_androidcontrol_mapping(self):
        action, _ = map_action({'action_type': 'click', 'x': 100, 'y': 600},
                               'androidcontrol', (200, 800), 'norm1000', False)
        self.assertEqual(action['args'], {'x': 500, 'y': 750})
        value, _ = map_action({'action_type': 'input_text', 'text': 'hello'},
                              'androidcontrol', (200, 800), 'norm1000', False)
        self.assertEqual(value['args'], {'text': 'hello', 'clear': False, 'enter': False})

    def test_odyssey_gesture_does_not_reverse_direction(self):
        value, assumptions = map_action({'action': 'SCROLL', 'info': [[400, 900], [450, 200]]},
                                        'guiodyssey', (200, 800), 'pixel', False)
        self.assertEqual(value['action'], 'drag')
        self.assertEqual(value['args'], {'x1': 80, 'y1': 720, 'x2': 90, 'y2': 160})
        self.assertTrue(assumptions)

    def test_history_unknown_results_and_terminal(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for i in range(3):
                Image.new('RGB', (200, 800)).save(root / f'{i}.png')
            ac = {'episode_id': '123', 'goal': 'Open settings',
                  'screenshots': ['0.png', '1.png', '2.png'],
                  'actions': [{'action_type': 'click', 'x': 100, 'y': 600},
                              {'action_type': 'navigate_back'}]}
            samples = convert_episode(ac, source='androidcontrol', image_root=root)
            self.assertEqual(len(samples), 2)
            self.assertIsNone(samples[0]['episode_success'])
            self.assertIsNone(samples[0]['episode_reward'])
            text = samples[1]['messages'][-2]['content'][-1]['text']
            self.assertIn('Recent actions:', text)
            self.assertIn('500', text)
            self.assertNotIn('Last result:', text)
            self.assertNotIn('key', text)  # current/future action not in history
            self.assertEqual(len(samples[1]['images']), 2)
            od = {'episode_id': '456', 'task_info': {'instruction': 'Open settings'},
                  'steps': [{'step': 0, 'screenshot': '0.png', 'action': 'CLICK', 'info': [[500, 750]]},
                            {'step': 1, 'screenshot': '1.png', 'action': 'COMPLETE', 'info': ''}]}
            converted = convert_episode(od, source='guiodyssey', image_root=root)
            self.assertEqual(json.loads(converted[-1]['messages'][-1]['content'])['args'], {'status': 'complete'})
            od['steps'][-1]['action'] = 'INCOMPLETE'
            self.assertEqual(convert_episode(od, source='guiodyssey', image_root=root), [])
            od['steps'][0]['info'] = [[1001, 200]]
            with self.assertRaises(ValueError):
                convert_episode(od, source='guiodyssey', image_root=root, only_complete=False)

    def test_cli_allowlist(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new('RGB', (20, 30)).save(root / 'frame.png')
            episodes = [{'episode_id': str(i), 'task_info': {'instruction': 'Done'},
                         'steps': [{'step': 0, 'screenshot': 'frame.png', 'action': 'COMPLETE'}]}
                        for i in range(2)]
            (root / 'input.json').write_text(json.dumps(episodes), encoding='utf-8')
            (root / 'ids.json').write_text('["1.json"]', encoding='utf-8')
            result = main(['guiodyssey', str(root / 'input.json'), '-o', str(root / 'out.jsonl'),
                           '--image-root', str(root), '--split', 'train', '--version', 'test',
                           '--episode-ids', str(root / 'ids.json')])
            self.assertEqual(result, 0)
            rows = (root / 'out.jsonl').read_text(encoding='utf-8').splitlines()
            self.assertEqual(len(rows), 1)
            self.assertEqual(json.loads(rows[0])['task_id'], '1')


if __name__ == '__main__':
    unittest.main()
