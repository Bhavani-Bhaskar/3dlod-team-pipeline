from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from auto_labeling.workflow_review import review_queue
from tests.test_workflow_export import _Catalog


class WorkflowReviewTests(unittest.TestCase):
    def test_queue_is_paginated_and_only_incomplete_frames(self):
        with TemporaryDirectory() as tmp:
            catalog = _Catalog(Path(tmp))
            class Store:
                def claims(self):return {}
                def progress(self, key):return {'000000': True}
                def snapshot(self, key):return []
            first = review_queue(catalog, Store(), 'Data', page=1, page_size=5)
            second = review_queue(catalog, Store(), 'Data', page=2, page_size=5)
            self.assertEqual(first['total'], 21)
            self.assertEqual(len(first['items']), 5)
            self.assertNotEqual(first['items'][0]['frame'], '000000')
            self.assertFalse({item['record'] + item['frame'] for item in first['items']} &
                             {item['record'] + item['frame'] for item in second['items']})


if __name__ == '__main__':
    unittest.main()
