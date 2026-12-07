"""Offline identity replay must never invent or numerically rewrite pixels."""
from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('evaluate_hand_identity',ROOT/'scripts/evaluate_hand_identity.py')
replay=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


def saved_hand(side='right'):
    return {'hand_id':side,'track_id':side,'detected':True,'hand_detected':True,
        'observed':True,'predicted':False,'is_prediction':False,
        'keypoints':[[100.123456,90.654321]for _ in range(20)]+[[None,None]],
        'raw_keypoints':[[100.123456,90.654321]for _ in range(20)]+[[321.25,90.]],
        'normalized_landmarks':[[.3128858,.4532716,-.015]for _ in range(20)]+[[1.0039,.45,.012]],
        'world_landmarks_m_diagnostic':[[.013,-.021,.034]for _ in range(21)],
        'point_valid_mask':[True]*20+[False], 'scores':[None]*21,
        'relative_z_normalized':[-.015]*20+[.012],
        'handedness_label':side.title(),'handedness_score':.97314453125,
        'point_confidence_available':False,'observation_source':'mediapipe_video'}


def missing(side):
    from ego_hand_pipeline.tracking import missing_hand
    return missing_hand(side)


class ReplayTests(unittest.TestCase):
    def test_reconstruct_retained_candidates_and_keep_original_label(self):
        row={'frame_index':10,'hands':{'right':saved_hand(),'left':missing('left')}}
        original=deepcopy(row)
        candidates,records=replay.reconstruct_candidates(row)
        self.assertEqual(row,original)
        self.assertEqual(len(candidates),1)
        self.assertEqual(candidates[0]['source_candidate_id'],'legacy-slot:right')
        self.assertEqual(candidates[0]['normalized_landmarks'],row['hands']['right']['normalized_landmarks'])
        self.assertEqual(candidates[0]['handedness_label'],'Right')
        self.assertEqual(records['legacy-slot:right']['slot'],'right')

    def test_reassignment_copies_masked_pixels_and_scores_without_rescaling(self):
        original=saved_hand()
        _,records=replay.reconstruct_candidates({'hands':{'right':original}})
        assigned={'left':{'detected':True,'source_candidate_id':'legacy-slot:right',
            'identity_source':'motion','identity_margin':4.2,'track_id':'left',
            'trajectory_id':'local-17','identity_evidence':{'anatomical_side_verified':False},
            'keypoints':[[999.,999.]]*21,'scores':[1.]*21}}
        hands,changes=replay.preserve_observations(assigned,records,('right','left'))
        for field in replay.OBSERVATION_FIELDS:
            self.assertEqual(hands['left'][field],original[field],field)
        self.assertEqual(hands['left']['hand_id'],'left')
        self.assertEqual(hands['left']['handedness_label'],'Right')
        self.assertEqual(hands['left']['original_source_slot'],'right')
        self.assertEqual(hands['left']['trajectory_id'],'local-17')
        self.assertEqual(hands['left']['identity_evidence'],assigned['left']['identity_evidence'])
        self.assertTrue(changes[0]['changed_original_slot'])
        self.assertFalse(hands['right']['detected'])
        self.assertEqual(hands['right']['keypoints'],[[None,None]]*21)

    def test_unknown_or_reused_candidate_is_rejected(self):
        _,records=replay.reconstruct_candidates({'hands':{'right':saved_hand()}})
        with self.assertRaisesRegex(ValueError,'unknown source_candidate_id'):
            replay.preserve_observations({'left':{'detected':True,'source_candidate_id':'invented'}},records,('left',))
        payload={'detected':True,'source_candidate_id':'legacy-slot:right'}
        with self.assertRaisesRegex(ValueError,'both hand identities'):
            replay.preserve_observations({'left':payload,'right':payload},records,('left','right'))

    def test_stream_preserves_integer_time_and_never_fills_missing_frame(self):
        calls=[]
        class FakeTracker:
            def __init__(self,settings):self.last_diagnostics={};self.settings=settings
            def assign(self,candidates,selected_hands,resolution,timestamp_ns,domain_mask):
                calls.append((timestamp_ns,len(candidates),domain_mask.shape))
                return {'left':{'detected':True,'source_candidate_id':candidates[0]['source_candidate_id'],
                    'identity_source':'motion','identity_margin':3.}}if candidates else {}
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);source_path=root/'original/frames.jsonl'
            source_path.parent.mkdir()
            origin=1796027240304169000
            rows=[{'frame_index':0,'timestamp_ns':origin,'resolution':[320,200],
                'hands':{'right':saved_hand(),'left':missing('left')}},
                {'frame_index':1,'timestamp_ns':origin+16667000,'resolution':[320,200],
                'hands':{'right':missing('right'),'left':missing('left')}}]
            source_path.write_text(''.join(json.dumps(row)+'\n'for row in rows),encoding='utf-8')
            before=source_path.read_bytes()
            source={'camera_id':'m01','frames_path':str(source_path),'frame_count':2,
                'resolution':[320,200],'selected_hands':['right','left'],
                'rectification':{'strict_valid_mask_all_true':True},
                'input_signature':{'video_bytes':123},'provenance':{'api':'originalSDK'}}
            manifest,counts=replay.replay_camera(source,root/'newcache',tracker_factory=FakeTracker)
            result=[json.loads(line)for line in Path(manifest['frames_path']).read_text().splitlines()]
            self.assertEqual([r['timestamp_ns']for r in result],[origin,origin+16667000])
            self.assertEqual(calls,[(origin,1,(200,320)),(origin+16667000,0,(200,320))])
            self.assertEqual(result[0]['hands']['left']['keypoints'],rows[0]['hands']['right']['keypoints'])
            self.assertFalse(result[1]['hands']['left']['detected'])
            self.assertEqual(result[1]['hands']['left']['keypoints'],[[None,None]]*21)
            self.assertEqual(manifest['input_signature'],source['input_signature'])
            self.assertEqual(manifest['identity_replay']['original_sdk_provenance'],source['provenance'])
            self.assertTrue(manifest['legacy_candidate_loss_possible'])
            self.assertFalse(manifest['identity_replay']['sdk_inference_run'])
            self.assertEqual(counts['changed_original_slot_count'],1)
            self.assertEqual(source_path.read_bytes(),before)

    def test_out_of_order_native_times_fail_before_manifest_commit(self):
        class FakeTracker:
            def __init__(self,settings):self.last_diagnostics={}
            def assign(self,*args,**kwargs):return {}
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);p=root/'original/frames.jsonl'
            p.parent.mkdir()
            p.write_text('\n'.join(json.dumps({'frame_index':i,'timestamp_ns':100-i,
                'hands':{},'resolution':[8,6]})for i in range(2))+'\n')
            source={'camera_id':'m02','frames_path':str(p),'frame_count':2,'resolution':[8,6]}
            with self.assertRaisesRegex(ValueError,'strictly increasing'):
                replay.replay_camera(source,root/'replay',tracker_factory=FakeTracker)
            self.assertFalse((root/'replay/m02/manifest.json').exists())

    def test_output_cannot_be_written_inside_original_camera_directory(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);p=root/'original/m02/frames.jsonl'
            p.parent.mkdir(parents=True);p.write_text('original must survive',encoding='utf-8')
            class FakeTracker:
                def __init__(self,settings):pass
            source={'camera_id':'m02','frames_path':str(p),'frame_count':1,'resolution':[8,6]}
            with self.assertRaisesRegex(ValueError,'isolated'):
                replay.replay_camera(source,root/'original',tracker_factory=FakeTracker)
            self.assertEqual(p.read_text(encoding='utf-8'),'original must survive')

    def test_actual_tracker_keeps_motion_identity_when_sdk_label_flips(self):
        from ego_hand_pipeline.hand_identity import HandIdentityTracker
        tracker=HandIdentityTracker()
        first={'hands':{'right':saved_hand()}}
        candidates,records=replay.reconstruct_candidates(first)
        origin=1796027240304169000
        for i in range(5):
            tracker.assign(candidates,('right','left'),[320,200],timestamp_ns=origin+i*16667000)
        second=saved_hand('left')
        candidates,records=replay.reconstruct_candidates({'hands':{'left':second}})
        assigned=tracker.assign(candidates,('right','left'),[320,200],timestamp_ns=origin+5*16667000)
        hands,changes=replay.preserve_observations(assigned,records,('right','left'))
        self.assertTrue(hands['right']['detected'])
        self.assertEqual(hands['right']['handedness_label'],'Left')
        self.assertEqual(hands['right']['keypoints'],second['keypoints'])
        self.assertTrue(changes[0]['changed_original_slot'])
        self.assertFalse(hands['left']['detected'])


if __name__=='__main__':
    unittest.main()
