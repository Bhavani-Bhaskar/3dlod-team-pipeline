from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from auto_labeling.batch import process_directory


class BatchTests(unittest.TestCase):
    def test_all_files_unique_frames_and_track_namespaces(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir()
            for name in ['recording_10_filtered.mcap','recording_2.mcap','recording_10.mcap']:
                (data/name).touch()
            cfg=root/'config.json';cfg.write_text('{"default_class":"Pedestrian"}')
            def fake_process(args):
                args.output.mkdir(parents=True)
                for name in ['points','proposals']:(args.output/name).mkdir()
                manifest={'source':str(args.mcap),'frames':[{'frame':'000000','source_index':0}]}
                (args.output/'manifest.json').write_text(json.dumps(manifest))
                (args.output/'proposals/000000.json').write_text(json.dumps({'frame':'000000','objects':[{'track_id':1}]}))
                np.savez_compressed(args.output/'points/000000.npz',points=np.zeros((2,4)))
            args=Namespace(directory=data,output=root/'batch',config=cfg,topic=None,stride=1,limit_per_file=None,exclude_filtered=False)
            with patch('auto_labeling.batch.process',side_effect=fake_process):process_directory(args)
            m=json.loads((args.output/'manifest.json').read_text())
            self.assertEqual(len(m['frames']),2)
            self.assertEqual([f['frame'] for f in m['frames']],['000000','000001'])
            self.assertEqual(Path(m['sources'][0]['path']).name,'recording_2.mcap')
            self.assertFalse(any('filtered' in item['path'] for item in m['sources']))
            for i,f in enumerate(m['frames']):
                d=json.loads((args.output/'proposals'/f'{f["frame"]}.json').read_text())
                self.assertEqual(d['objects'][0]['track_id'],f'{i}:1')
                self.assertEqual(d['source_mcap'],m['sources'][i]['path'])
                self.assertEqual(np.load(args.output/'points'/f'{f["frame"]}.npz')['points'].shape,(2,4))
