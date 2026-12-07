import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ego_hand_pipeline.calibration import (calibrate_subject, robust_beta,
    metric_reference_confirmed, commit_subject)


class SubjectCalibrationTests(unittest.TestCase):
    def test_both_hands_publish_independent_beta_scale_and_model_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);photos=root/'photos';photos.mkdir()
            (photos/'both.jpg').write_bytes(b'fixture image')
            repo=root/'wilor'
            for path in ('mano_data/MANO_RIGHT.pkl','mano_data/MANO_LEFT.pkl',
                         'pretrained_models/wilor_final.ckpt','pretrained_models/model_config.yaml'):
                p=repo/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'fixture asset')
            python=root/'python.exe';python.write_bytes(b'fixture python')
            task=root/'hand.task';task.write_bytes(b'fixture task')
            guide={'subject_id':'test_subject','wilor_repo':str(repo),'mediapipe_model_path':str(task),
                'mano_model_paths':{side:str(repo/f'mano_data/MANO_{side.upper()}.pkl') for side in ('right','left')},
                'metric_reference':{'width_confirmed':True,'ruler_width_mm':28.},
                'images':[{'file':'both.jpg','plane':{'manually_reviewed':True,
                    'image_points':[[0,0],[100,0],[100,28],[0,28]],
                    'plane_points_mm':[[0,0],[100,0],[100,28],[0,28]],'ruler_width_mm':28.}}]}
            hands={}
            for side,width in [('right',60),('left',50)]:
                points=np.zeros((21,2));points[5]=[10,10];points[17]=[10+width,10]
                hands[side]={'detected':True,'keypoints':points.tolist(),'point_valid_mask':[True]*21}
            detection={'images':[{'file':'both.jpg','hands':hands}], 'provenance':{}}
            def worker(args,**kwargs):
                Path(args[args.index('--output')+1]).write_text(json.dumps(detection),encoding='utf-8')
            class Model:
                faces=torch.tensor([[0,1,2]])
                def __call__(self,*args,**kwargs):
                    joints=torch.zeros((1,21,3));joints[0,17,0]=.07
                    return {'joints':joints,'vertices':torch.zeros((1,3,3))}
            predictions={'right':[{'beta':[.1]*10,'file':'both.jpg'}],
                         'left':[{'beta':[-.2]*10,'file':'both.jpg'}]}
            with patch('ego_hand_pipeline.calibration.subprocess.run',side_effect=worker), \
                    patch('ego_hand_pipeline.calibration.calibration_previews',return_value=[]), \
                    patch('ego_hand_pipeline.calibration.estimate_betas',return_value=predictions), \
                    patch('ego_hand_pipeline.calibration.make_hand_model',return_value=Model()) as models:
                result=calibrate_subject(photos,'test_subject','both',guide,root,mediapipe_python=python,progress=False)
            self.assertTrue(result['complete'])
            self.assertEqual([call.args[0] for call in models.call_args_list],['right','left'])
            right=json.loads((root/'calibration/subjects/test_subject/right.json').read_text())
            left=json.loads((root/'calibration/subjects/test_subject/left.json').read_text())
            np.testing.assert_allclose(right['betas'],[.1]*10)
            np.testing.assert_allclose(left['betas'],[-.2]*10)
            self.assertAlmostEqual(right['scale'],60/70,places=6)
            self.assertAlmostEqual(left['scale'],50/70,places=6)

    def test_beta_median_resists_one_extreme_photo(self):
        records=[{'beta':[x]*10} for x in (1.,1.1,100.)]
        beta,mad=robust_beta(records)
        np.testing.assert_allclose(beta,1.1)
        np.testing.assert_allclose(mad,.1)

    def test_metric_confirmation_is_explicit(self):
        self.assertFalse(metric_reference_confirmed({}))
        self.assertFalse(metric_reference_confirmed({'metric_reference':{'width_confirmed':False}}))
        self.assertTrue(metric_reference_confirmed({'metric_reference':{'width_confirmed':True}}))

    def test_directory_commit_rejects_overwrite_and_explicit_overwrite_preserves_backup(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);old=root/'test_subject';pending=root/'.pending'
            old.mkdir();pending.mkdir()
            (old/'right.json').write_text('old')
            (pending/'right.json').write_text('new')
            (pending/'subject.json').write_text('{}')
            with self.assertRaises(FileExistsError):
                commit_subject(pending,old)
            self.assertEqual((old/'right.json').read_text(),'old')
            backup=commit_subject(pending,old,overwrite=True)
            self.assertEqual((old/'right.json').read_text(),'new')
            self.assertEqual((backup/'right.json').read_text(),'old')

    def test_unconfirmed_ruler_caches_real_shape_evidence_without_publishing_scale(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);photos=root/'photos';photos.mkdir()
            (photos/'a.jpg').write_bytes(b'fixture image')
            repo=root/'wilor'
            for path in ('mano_data/MANO_RIGHT.pkl','pretrained_models/wilor_final.ckpt','pretrained_models/model_config.yaml'):
                p=repo/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'fixture asset')
            python=root/'python.exe';python.write_bytes(b'fixture python')
            task=root/'hand.task';task.write_bytes(b'fixture model')
            guide={'subject_id':'test_subject','wilor_repo':str(repo),'mediapipe_model_path':str(task),
                'mano_model_paths':{'right':str(repo/'mano_data/MANO_RIGHT.pkl')},
                'metric_reference':{'width_confirmed':False},'images':[{'file':'a.jpg','use_for_beta':True,
                    'plane':{'manually_reviewed':True,'image_points':[[0,0],[100,0],[100,28],[0,28]],
                        'plane_points_mm':[[0,0],[100,0],[100,28],[0,28]],'ruler_width_mm':28.}}]}
            points=np.zeros((21,2));points[5]=[10,10];points[17]=[70,10]
            detection={'images':[{'file':'a.jpg','hands':{'right':{'detected':True,
                'keypoints':points.tolist(),'point_valid_mask':[True]*21}}}], 'provenance':{}}
            def worker(args,**kwargs):
                destination=Path(args[args.index('--output')+1])
                destination.write_text(json.dumps(detection),encoding='utf-8')
            with patch('ego_hand_pipeline.calibration.subprocess.run',side_effect=worker) as sdk, \
                 patch('ego_hand_pipeline.calibration.calibration_previews',return_value=[]), \
                 patch('ego_hand_pipeline.calibration.estimate_betas',return_value={'right':[{'beta':[.1]*10,'file':'a.jpg'}]}) as beta:
                result=calibrate_subject(photos,'test_subject','right',guide,root,mediapipe_python=python,progress=False)
                self.assertEqual(result['status'],'beta_ready_metric_reference_unconfirmed')
                self.assertFalse(result['complete'])
                self.assertFalse((root/'calibration/subjects/test_subject').exists())
                self.assertTrue((root/'.cache/calibration/test_subject/beta_cache.json').is_file())
                self.assertAlmostEqual(result['provisional_metric_measurements']['right']['median_mm'],60.)
                second=calibrate_subject(photos,'test_subject','right',guide,root,mediapipe_python=python,progress=False)
                self.assertFalse(second['complete'])
                self.assertEqual(sdk.call_count,1)
                self.assertEqual(beta.call_count,1)


if __name__=='__main__':unittest.main()
