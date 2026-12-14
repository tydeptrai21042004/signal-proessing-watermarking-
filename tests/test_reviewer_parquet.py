import hashlib, io, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from watermark_pipeline.benchmark import reviewer_negatives as sn

class ParquetTests(unittest.TestCase):
    def test_shard_selection_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def fake_file(dest,index):
                p=dest/f'train-{index:05d}-of-00040.parquet';p.write_bytes(str(index).encode());return p
            def fake_rows(path,seed):
                index=int(path.name.split('-')[1])
                for i in range(index*10,index*10+10):
                    b=io.BytesIO();Image.fromarray(np.full((32,32,3),i*9,np.uint8)).save(b,format='JPEG')
                    yield {'id':i,'coco_url':f'http://images.cocodataset.org/train2017/{i:012d}.jpg','image':{'bytes':b.getvalue()}}
            duplicate=hashlib.sha256(np.zeros((512,512,3),np.uint8).tobytes()).hexdigest()
            manifest={'hosts':[{'id':'original','dataset':'bundled','split':'test','pixel_sha256':duplicate}]}
            with patch.object(sn,'_parquet_file',side_effect=fake_file) as f,patch.object(sn,'parquet_rows',side_effect=fake_rows),patch.object(sn,'fetch',side_effect=AssertionError('official download forbidden')):
                rows=sn.selective(manifest,root,3,2)
                self.assertEqual(len(rows),5);self.assertEqual(f.call_count,2)
                self.assertEqual(sum(h['split']=='negative_calibration' for h in rows),3)
                self.assertEqual(len({h['pixel_sha256'] for h in rows}),5)
                self.assertNotIn(duplicate,{h['pixel_sha256'] for h in rows})
                self.assertEqual(rows,sn.selective(manifest,root,3,2));self.assertEqual(f.call_count,2)
                Path(rows[0]['path']).write_bytes(b'corrupt')
                self.assertEqual(rows,sn.selective(manifest,root,3,2));self.assertEqual(f.call_count,4)
    def test_real_parquet_schema(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest('pyarrow unavailable locally; required in Kaggle')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'fixture.parquet'
            table=pa.table({'id':[1,2],'coco_url':['http://images.cocodataset.org/train2017/000000000001.jpg','http://images.cocodataset.org/train2017/000000000002.jpg'],'image':pa.array([{'bytes':b'a','path':None},{'bytes':b'b','path':None}],type=pa.struct([('bytes',pa.binary()),('path',pa.string())]))})
            pq.write_table(table,path,row_group_size=1)
            self.assertEqual({r['id']:r['image']['bytes'] for r in sn.parquet_rows(path,42)},{1:b'a',2:b'b'})
    def test_download_failure_isolated(self):
        from watermark_pipeline.benchmark import reviewer_supplement as run
        from watermark_pipeline.benchmark.data import payload_manifest
        from watermark_pipeline.benchmark.active_proposal import Profile, key_fingerprint
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); out=root/'reviewer_supplement';out.mkdir()
            profile=Profile(metadata={'key_fingerprint':key_fingerprint()})
            run.dump(out/'point_calibration.json',{'profile':profile.as_dict()})
            hosts=[]
            for split,count in [('test',32),('development',20),('negative_calibration',1100),('negative_test',3800)]:
                for i in range(count):
                    h=f'{split}_{i}';hosts.append({'id':h,'split':split,'pixel_sha256':h,'dataset':'fixture'})
            manifest={'seed':42,'watermarks':payload_manifest(run.ROOT),'hosts':hosts}
            events=[]
            def tasks(out,kind,records,workers):
                events.append((kind,len(records)))
            def baseline(*args):
                events.append(('baseline',128));return {'records':128,'failed':0,'unit_test_exit_code':0}
            def fail(*args,**kwargs):
                events.append(('acquisition',3100));raise OSError('simulated network failure')
            with patch.object(run,'run_tasks',side_effect=tasks),patch.object(run,'baseline_checks',side_effect=baseline),patch.object(run,'selective',side_effect=fail),patch.object(run,'reports',return_value=[]):
                self.assertEqual(run.run_supplement(manifest,profile,root,root),2)
            self.assertEqual(events,[('positive',224),('baseline',128),('acquisition',3100),('negative',4900)])
            status=run.read(out/'status.json');self.assertFalse(status['measurement_complete']);self.assertEqual(status['negative_extractions_planned'],17800)
            self.assertEqual(status['baseline']['records'],128);self.assertIn('simulated network failure',status['negative_acquisition_error'])
            self.assertEqual(run.read(root/'progress_reviewer-supplement.json')['planned'],20840)
            self.assertEqual(run.read(out/'negative_acquisition.json')['status'],'failed')

if __name__=='__main__':unittest.main()
