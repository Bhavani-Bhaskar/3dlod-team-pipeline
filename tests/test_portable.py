import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from auto_labeling.lazy import LazyCatalog
from auto_labeling.portable import export_worker_results, import_worker_results, make_worker_package, record_id
from auto_labeling.team_store import TeamStore


PROJECT=Path(__file__).resolve().parents[1]
CONFIG=PROJECT/'configs'/'recording_0.json'


class PortableTeamTests(unittest.TestCase):
    def test_assignment_filters_exact_recordings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir()
            for name in ['a.mcap','b.mcap','c.mcap']:(data/name).touch()
            catalog=LazyCatalog(data,root/'cache',CONFIG,include_names=['c.mcap','a.mcap'])
            self.assertEqual([p.name for p in catalog.sources.values()],['c.mcap','a.mcap'])
            with self.assertRaises(FileNotFoundError):
                LazyCatalog(data,root/'other',CONFIG,include_names=['missing.mcap'])

    def test_package_export_and_dry_run_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'data';data.mkdir();cache=root/'master';names=['a.mcap','b.mcap']
            for name in names:
                (data/name).touch();rid=record_id(name)
                record=cache/'records'/rid
                for sub in ['points','proposals','reviews','images']:(record/sub).mkdir(parents=True,exist_ok=True)
                (record/'manifest.json').write_text(json.dumps({'config':json.loads(CONFIG.read_text())}))
            store=TeamStore(cache/'team.sqlite3');store.add_user('owner','a-long-owner-password')
            destination=root/'worker'
            make_worker_package(PROJECT,cache,data,destination,'alice',names)
            assignment=json.loads((destination/'worker.json').read_text())
            self.assertEqual([r['name'] for r in assignment['recordings']],names)
            self.assertEqual(sorted(p.name for p in (destination/'outputs/team/records').iterdir()),sorted(record_id(n) for n in names))
            rid=record_id('a.mcap');review={'frame':'000000','objects':[],'review_complete':True,'reviewer':'alice','revision':1}
            with sqlite3.connect(destination/'outputs/team/team.sqlite3') as db:
                db.execute('INSERT INTO reviews VALUES(?,?,?,?)',(rid,'000000',1,json.dumps(review)))
            result_zip=root/'alice-results.zip'
            self.assertEqual(export_worker_results(destination,result_zip),1)
            report=import_worker_results(result_zip,cache,False)
            self.assertEqual(report['ready'],1)
            self.assertFalse(report['applied'])


if __name__=='__main__':unittest.main()
